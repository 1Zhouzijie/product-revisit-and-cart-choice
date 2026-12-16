"""Build one pre-cart revisit per eligible session, using millisecond timestamps."""

import csv
import gzip
import io
import json
import zipfile
from array import array
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

GAP = 30 * 60 * 1000
EVENTS = {
    "view": 0,
    "addtocart": 1,
    "transaction": 2,
    "cart": 1,
    "purchase": 2,
    "remove_from_cart": 3,
}
ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"


def read_events(path):
    users, times, items, kinds = array("I"), array("q"), array("I"), array("B")
    with zipfile.ZipFile(path) as archive:
        (filename,) = [name for name in archive.namelist() if Path(name).name == "events.csv"]
        with archive.open(filename) as stream:
            reader = csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
            assert next(reader) == ["timestamp", "visitorid", "event", "itemid", "transactionid"]
            for time, visitor, kind, item, _ in reader:
                users.append(int(visitor))
                times.append(int(time))
                items.append(int(item))
                kinds.append(EVENTS[kind])
    users, times, items, kinds = map(np.asarray, (users, times, items, kinds))
    order = np.lexsort((kinds, items, times, users))
    arrays = [column[order] for column in (users, times, items, kinds)]
    distinct = np.r_[True, np.logical_or.reduce([v[1:] != v[:-1] for v in arrays])]
    return [v[distinct] for v in arrays], len(users)


@lru_cache(maxsize=8192)
def timestamp_ms(value):
    if not value.endswith(" UTC"):
        raise ValueError(f"Missing UTC marker in {value}")
    return int(datetime.fromisoformat(value[:-4]).replace(tzinfo=timezone.utc).timestamp() * 1000)


def hash_users(values):
    """SplitMix64 applied to user ID plus the locked seed, with unsigned wrap."""
    with np.errstate(over="ignore"):
        z = (
            np.asarray(values, dtype=np.uint64)
            + np.uint64(20261211)
            + np.uint64(0x9E3779B97F4A7C15)
        )
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def sample_sessions(arrays, start_ms=0, end_ms=2**60, category=None):
    users, times, items, kinds = arrays
    starts = np.r_[
        0, np.flatnonzero((users[1:] != users[:-1]) | (times[1:] - times[:-1] > GAP)) + 1
    ]
    ends = np.r_[starts[1:], len(users)]
    complete = (times[starts] >= start_ms + GAP) & (times[ends - 1] + GAP < end_ms)
    usable = complete & (ends - starts >= 5)
    rows = []
    audit = Counter(
        total_sessions=len(starts),
        month_edge_sessions_excluded=int((~complete).sum()),
        complete_sessions_with_at_least_five_events=int(usable.sum()),
    )
    for first, last in zip(starts[usable], ends[usable]):
        first, last = int(first), int(last)
        seen = set()
        for pos in range(first, min(first + 20, last)):
            if kinds[pos] != EVENTS["view"]:
                audit["nonview_before_first_eligible_anchor"] += 1
                break
            if pos + 1 < last and times[pos] == times[pos + 1]:
                audit["ambiguous_clock_before_or_at_first_eligible_anchor"] += 1
                break
            item = int(items[pos])
            if pos - first < 4 or item not in seen:
                seen.add(item)
                continue
            label4 = 0
            carts = np.flatnonzero(kinds[pos + 1 : last] == EVENTS["cart"]) + pos + 1
            if len(carts):
                first_cart_items = np.unique(items[carts[times[carts] == times[carts[0]]]])
                if len(first_cart_items) != 1 and (start_ms or item in first_cart_items):
                    audit["multiple_distinct_first_cart_items_tied_excluded"] += 1
                    break
                destination = int(first_cart_items[0])
                label4 = 1 if destination == item else 2 if destination in seen else 3
            # Follow-up is confined to this session and never enters the design matrix.
            following = np.arange(pos + 1, last)
            same = following[items[following] == item]
            added = times[same[kinds[same] == 1]]
            bought = times[same[kinds[same] == 2]]
            removed = times[same[kinds[same] == 3]]
            rows.append(
                {
                    "time": int(times[pos]),
                    "user": int(users[first]),
                    "end_time": int(times[last - 1]),
                    "items": items[first : pos + 1].tolist(),
                    "times": times[first : pos + 1].tolist(),
                    "label": min(label4, 2),
                    "category": int(category[pos]) if category is not None else 0,
                    "ever": bool(added.size),
                    "buy": bool(bought.size),
                    "after": bool(added.size and bought.size and bought[-1] > added[0]),
                    "remove": bool(added.size and removed.size and removed[-1] > added[0]),
                }
            )
            break
    rows.sort(key=lambda r: (r["time"], r["user"]))
    if not rows:
        raise ValueError("No qualifying anchors.")
    return rows, dict(audit)


def select_visitors(rows, month):
    """Keep whole visitors. The marketplace first uses a 10% hash screen."""
    if month == 10:
        return rows
    ids, counts = np.unique([r["user"] for r in rows], return_counts=True)
    if month == 0:
        order = np.argsort(hash_users(ids))
        target = 18712
    else:
        order = sorted(
            range(len(ids)),
            key=lambda i: sha256(f"beauty2019{month}-v1:{ids[i]}".encode()).digest(),
        )
        target = 18700
    cutoff = np.argmin(abs(np.cumsum(counts[order]) - target)) + 1
    keep = set(ids[order[:cutoff]].tolist())
    return [r for r in rows if r["user"] in keep]


@lru_cache(maxsize=500000)
def market_eligible(user):
    mask = (1 << 64) - 1
    z = (user + 20261211 + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return (z ^ (z >> 31)) % 10 == 0


def read_month(path, marketplace):
    users, times, items, kinds, cats = array("Q"), array("q"), array("Q"), array("B"), array("Q")
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        u, t, i, k, c = [
            header.index(h)
            for h in ("user_id", "event_time", "product_id", "event_type", "category_id")
        ]
        for row in reader:
            user = int(row[u])
            if marketplace and not market_eligible(user):
                continue
            users.append(user)
            times.append(timestamp_ms(row[t]))
            items.append(int(row[i]))
            kinds.append(EVENTS[row[k]])
            cats.append(int(row[c] or 0))
    return sorted_events([np.asarray(a) for a in (users, times, items, kinds, cats)])


def sorted_events(cols):
    order = np.lexsort(tuple(reversed(cols[:4])))
    cols = [v[order] for v in cols]
    keep = np.r_[True, np.logical_or.reduce([a[1:] != a[:-1] for a in cols[:4]])]
    return [a[keep] for a in cols]


def monthly_rows(cols, month):
    start, end = [
        int(
            datetime(2019 + (m == 13), 1 if m == 13 else m, 1, tzinfo=timezone.utc).timestamp()
            * 1000
        )
        for m in (month or 10, (month or 10) + 1)
    ]
    rows, _ = sample_sessions(cols[:4], start, end, cols[4] if month else None)
    return select_visitors(rows, month)


def make_split(rows, october_n=0):
    times = np.array([r["time"] for r in rows])
    closed = np.array([r["end_time"] for r in rows]) + GAP
    if october_n:
        limit = times[october_n * 8 // 10]
        split = (times >= limit).astype(int)
        split[october_n:] = 2
        split[(split == 0) & (closed >= limit)] = -1
    else:
        i, j = len(rows) * 7 // 10, len(rows) * 8 // 10
        split = np.zeros(len(rows), int)
        split[i:j], split[j:] = 1, 2
        split[((split == 0) & (closed >= times[i])) | ((split == 1) & (closed >= times[j]))] = -1
    for fold in (0, 1):
        assert closed[split == fold].max() < times[split == fold + 1].min()
    return split


def verify(path, digest):
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} missing. Obtain original inputs listed in data/sources.json."
        )
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}. Check the source version.")


def save_rows(name, rows):
    WORK.mkdir(exist_ok=True)
    with (WORK / f"{name}.jsonl").open("w", encoding="utf8") as f:
        for r in rows:
            print(json.dumps(r, separators=(",", ":")), file=f)
    print(name, len(rows), flush=True)


def prepare(site):
    earlier = set()
    for src in json.loads((ROOT / "data/sources.json").read_text()):
        path = ROOT / src["path"]
        if site != "all" and site not in path.relative_to(ROOT / "data/raw").as_posix():
            continue
        verify(path, src["sha256"])
        if path.suffix == ".zip":
            rows, _ = sample_sessions(read_events(path)[0])
            save_rows("retailrocket", rows)
        else:
            is_market = path.parent.name == "marketplace"
            month = 0 if is_market else {"Oct": 10, "Nov": 11, "Dec": 12}[path.name[5:8]]
            rows = monthly_rows(read_month(path, is_market), month)
            if month:
                for r in rows:
                    r["seen"] = r["user"] in earlier
                earlier.update(r["user"] for r in rows)
            save_rows(f"cosmetics_{month}" if month else "marketplace", rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--site", choices=("all", "retailrocket", "cosmetics", "marketplace"), default="all"
    )
    prepare(parser.parse_args().site)
