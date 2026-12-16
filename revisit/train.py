"""Fit each site chronologically. October cosmetics models serve both later months."""

import argparse
import json

import numpy as np

from .cohort import WORK, make_split
from .metrics import SEEDS
from .models import (
    CLOCK,
    adjacent_windows,
    build_features,
    lr_input,
    rcs,
    select_and_predict,
)

SITES = {
    "retailrocket": ["Retailrocket"],
    "cosmetics": ["美妆11月", "美妆12月"],
    "marketplace": ["多品类"],
}


def read_rows(file, folder=WORK):
    with (folder / f"{file}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def dataset(site, folder=WORK):
    if site == "cosmetics":
        oct_rows, nov, dec = [read_rows(f"cosmetics_{month}", folder) for month in [10, 11, 12]]
        rows = oct_rows + nov + dec
        split = make_split(rows, len(oct_rows))
        window = np.r_[np.zeros(len(oct_rows) + len(nov), int), np.ones(len(dec), int)]
    else:
        rows = read_rows(site, folder)
        split = make_split(rows)
        window = np.zeros(len(rows), int)
    return rows, split, window


def build(site, condition, folder=WORK):
    rows, split, window = dataset(site, folder)
    pace = condition == "pace"
    if pace:
        ix, k, _, prior, revisit, _ = adjacent_windows(rows, 1)
        rows = [rows[i] for i in ix]
        split, window = split[ix], window[ix]
    else:
        k = np.array([r["items"][-2::-1].index(r["items"][-1]) for r in rows])
    y = np.array([r["label"] for r in rows], dtype=np.int64)
    train, valid = [np.flatnonzero(split == j) for j in (0, 1)]
    tests = {
        name: np.flatnonzero((split == 2) & (window == j)) for j, name in enumerate(SITES[site])
    }
    raw = build_features(rows, split)
    if pace:
        np.testing.assert_allclose(raw[:, CLOCK], np.log1p(revisit / 1000))
        raw = np.column_stack([raw, np.log1p(prior / 1000)])
    x = (raw - raw[train].mean(0)) / raw[train].std(0).clip(1e-6)
    outputs = {}
    for name, idx in tests.items():
        d = dict(
            label=y[idx],
            index=idx,
            visitor=np.array([rows[j]["user"] for j in idx]),
            lag=k[idx],
            seeds=np.array(SEEDS),
        )
        if pace:
            # The original quartiles and pace strata were set using training carts only.
            base = (split == 0) & (y > 0)
            d.update(
                prior_seconds=prior[idx] / 1000,
                revisit_seconds=revisit[idx] / 1000,
                cuts=np.quantile(revisit[base] / 1000, [0.25, 0.5, 0.75]),
                pace=np.quantile(prior[base] / 1000, [1 / 3, 2 / 3]),
                deciles=np.quantile(prior[base] / 1000, np.arange(1, 10) / 10),
            )
            for key in ["category", "seen", "ever", "buy", "after", "remove"]:
                d[key] = np.array([rows[j].get(key, False) for j in idx])
        outputs[name] = d
    return rows, x, raw, k, y, train, valid, tests, outputs


def train_models(site, condition, folder=WORK, neural=True):
    rows, x, raw, k, y, tr, va, tests, outputs = build(site, condition, folder)
    pace = condition == "pace"
    cart_train, cart_valid = tr[y[tr] > 0], va[y[va] > 0]
    test = np.concatenate(list(tests.values()))
    if neural:
        from .transformer import train_pair

        train_pair(site, pace, rows, x, y, tr, va, tests, outputs)
    designs = {}
    for arm, show in [("without", False), ("with", True)]:
        z = lr_input(x, k, show)
        designs[arm] = np.column_stack([z, x[:, -1]]) if pace else z
    if pace:
        extra, _ = rcs(raw[:, CLOCK], tr)
        designs["spline"] = np.column_stack((designs["with"], extra))
    for arm, design in designs.items():
        pred = []
        for truth, t, v in [(y > 0, tr, va), (y == 1, cart_train, cart_valid)]:
            pred.append(select_and_predict(design, truth, t, v, test)[0])
        offset = 0
        for name, idx in tests.items():
            outputs[name]["lr_" + arm] = np.column_stack(pred)[None, offset : offset + len(idx)]
            offset += len(idx)
    return outputs


def train(site, condition, folder=WORK):
    outputs = train_models(site, condition, folder)
    for name, d in outputs.items():
        np.savez_compressed(folder / f"{condition}_{name}.npz", **d)
        print(name, condition, len(d["label"]), flush=True)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=["all", *SITES], default="all")
    args = parser.parse_args()
    for site in SITES if args.site == "all" else [args.site]:
        for condition in ["steps", "pace"]:
            train(site, condition)
