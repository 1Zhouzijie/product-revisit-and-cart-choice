"""Standardized outcomes on common support across all four revisit bands."""

from collections import defaultdict

import numpy as np

SEED = 20261212
BANDS = ["最快", "较快", "较慢", "最慢"]
MAIN = ["首件是A", "首件是其他商品", "加购任意商品", "已加购时首件是A"]
FOLLOW = ["曾加购A", "只加购其他商品", "已加购时后来才加购A", "已加购时曾加购A", "曾加购A时首件是A"]
BUY = ["同次购买A", "先加购再购买A", "曾加购A后购买A", "曾加购A后移除A"]
SCOPES = ["主样本", "控制A类目", "剔除连续重看", "排除前月抽样访客", "各档至少五次"]


def div(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y > 0)


def summary(x):
    finite = np.isfinite(x[1:])
    n = int(finite.sum())
    lo, hi = np.quantile(x[1:][finite], [0.025, 0.975]) if n > 0 else (np.nan, np.nan)
    return dict(下界95=lo, 上界95=hi, 有效重抽次数=n)


def run(d, scope, records, reps):
    B = reps
    site = d["site"]
    sel = np.ones_like(d["seen"], dtype=bool)
    if scope == "剔除连续重看":
        sel = d["k"] >= 1
    if scope == "排除前月抽样访客":
        sel = ~d["seen"]
    threshold = 5 if scope == "各档至少五次" else 1
    user, band, prior, cat, k = [d[name][sel] for name in ("user", "band", "prior", "cat", "k")]
    L = d["labels"][:, sel]
    persons, inv = np.unique(user, return_inverse=True)
    keys, h = np.unique(
        np.stack([k, prior, cat if scope == "控制A类目" else 0 * k], 1), axis=0, return_inverse=True
    )
    cell = 4 * h + band
    cells = len(keys) * 4

    def counts(count):
        return np.stack(
            [np.bincount(cell, weights=count * label, minlength=cells) for label in L]
        ).reshape(len(L), -1, 4)

    def standardize(a):
        n = a[0]
        valid = n.min(1) >= threshold
        w = np.zeros(len(keys))
        if not valid.any():
            return np.full((len(L) - 1, 4), np.nan), w
        w[valid] = 1 / np.sum(1 / n[valid], axis=1)
        w /= w.sum()
        return np.einsum("shb,h->sb", a[1:, valid, :] / n[valid], w[valid]), w

    observed = counts(np.ones(len(user)))
    point, w = standardize(observed)
    covered = w > 0
    assert covered.any()
    yes = covered[h]
    raw = np.bincount(band, minlength=4)
    counts4 = observed[:, covered].sum(1).astype(int)
    e = counts4[0]
    # Keep one shared test-visitor draw for the four bands and every event.
    rng = np.random.default_rng(SEED)
    F = np.empty((B + 1, *point.shape))
    F[0] = point
    for i in range(1, B + 1):
        m = np.bincount(rng.integers(len(persons), size=len(persons)), minlength=len(persons))
        F[i] = standardize(counts(m[inv]))[0]
    a, b, c, ever = F[:, :4].transpose(1, 0, 2)
    np.testing.assert_allclose(a + b, c, atol=1e-12, rtol=0)
    assert np.all((ever >= a - 1e-12) | ~np.isfinite(ever))
    q = div(a, c)
    ce = div(ever, c)
    late = div(ever - a, c)
    rank = div(a, ever)
    np.testing.assert_allclose(q + late, ce, atol=1e-12, rtol=0)
    results = [a, b, c, q, ever, c - ever, late, ce, rank]
    names = MAIN + FOLLOW
    if d["beauty"]:
        buy, after, rem = F[:, 4:].transpose(1, 0, 2)
        results.extend((buy, after, div(after, ever), div(rem, ever)))
        names += BUY
    rates = np.stack(results, axis=1) * 100
    if scope == "主样本":
        assert np.isfinite(rates[:, :4]).all()
    meta = dict(站点=site, 范围=scope)
    base = dict(
        **meta,
        合格访问=len(user),
        合格访客=len(persons),
        可比层数=int(covered.sum()),
        可比访客=len(np.unique(user[yes])),
        可比访问合计=int(yes.sum()),
        可比加购合计=int(e.sum() and counts4[3].sum()),
        回访秒数切点一=d["cuts"][0],
        回访秒数切点二=d["cuts"][1],
        回访秒数切点三=d["cuts"][2],
        前段秒数切点一=d["pace"][0],
        前段秒数切点二=d["pace"][1],
        连续重看层权重=float(w[keys[:, 0] == 0].sum()),
    )
    records["样本与门槛"].append(base)
    for i, name in enumerate(names):
        metric = rates[:, i]
        dest = "" if i < 4 else "后续"
        for z in range(4):
            m = (band == z) & yes
            r = metric[:, z]
            records[dest + "四档比例"].append(
                dict(
                    **meta,
                    档号=z + 1,
                    分组=BANDS[z],
                    指标=name,
                    比例百分比=r[0],
                    **summary(r),
                    分档访问=int(raw[z]),
                    可比访问=e[z],
                    可比访客=len(np.unique(user[m])),
                    加购访问=counts4[3, z],
                    首件A访问=counts4[1, z],
                    首件其他访问=counts4[2, z],
                    曾加购A访问=counts4[4, z],
                    回访秒数下界不含=0 if z == 0 else d["cuts"][z - 1],
                    回访秒数上界含=d["cuts"][z] if z < 3 else "无上限",
                )
            )
        gap = metric[:, 3] - metric[:, 0]
        extra = ["", ""]
        if i < 2 and np.isfinite(gap[1:]).any():
            extra = np.nanquantile(gap[1:], [0.0125, 0.9875])
        records[dest + "两端差异"].append(
            dict(
                **meta,
                指标=name,
                最快组百分比=metric[0, 0],
                最慢组百分比=metric[0, 3],
                差值百分点=gap[0],
                **summary(gap),
                最快组可比访问=e[0],
                最慢组可比访问=e[3],
                两分项同时下界=extra[0],
                两分项同时上界=extra[1],
            )
        )
        if scope == "主样本" and i < 4:
            for z in range(3):
                change = metric[:, z + 1] - metric[:, z]
                ci = np.quantile(change[1:], [0.025 / 3, 1 - 0.025 / 3])
                records["相邻档差异"].append(
                    dict(
                        **meta,
                        指标=name,
                        较慢档=z + 2,
                        较快档=z + 1,
                        差值百分点=change[0],
                        **summary(change),
                        三次比较同时下界=ci[0],
                        三次比较同时上界=ci[1],
                    )
                )
    # Conditional first A = conditional ever A * first among ever A.
    mix = 100 * (ce[:, 3] - ce[:, 0]) * (rank[:, 3] + rank[:, 0]) / 2
    order = 100 * (rank[:, 3] - rank[:, 0]) * (ce[:, 3] + ce[:, 0]) / 2
    target = (q[:, 3] - q[:, 0]) * 100
    ok = np.isfinite(mix + order)
    np.testing.assert_allclose((mix + order)[ok], target[ok], atol=1e-10, rtol=0)
    for name, arr in [
        ("首件率差", target),
        ("是否入车部分", mix),
        ("顺序部分", order),
        ("入车部分减顺序部分", mix - order),
    ]:
        records["入车与顺序分解"].append(dict(**meta, 指标=name, 差值百分点=arr[0], **summary(arr)))

    return base, rates, names


def point_weights(d):
    """直接按访问算权重及原始样本的各档计数，独立于四档原有的层汇总程序。"""
    strata = np.column_stack((d["k"], d["prior"]))
    keys, h = np.unique(strata, axis=0, return_inverse=True)
    h, b = h.ravel(), d["band"]
    n = np.zeros((len(keys), 4), int)
    np.add.at(n, (h, b), 1)
    keep = n.min(axis=1) > 0
    layer = np.zeros(len(keys))
    layer[keep] = 1.0 / (1.0 / n[keep]).sum(axis=1)
    layer /= layer.sum()
    wt = layer[h] / n[h, b]
    np.testing.assert_allclose(np.bincount(b, weights=wt), 1)
    return wt


def followup(site, d, rates, names):
    """原四档权重不变。每轮先计算联合比例，再条件化到首件为其他的访问。"""
    a, o, ever, only = [
        rates[:, names.index(name), :]
        for name in ("首件是A", "首件是其他商品", "曾加购A", "只加购其他商品")
    ]
    np.testing.assert_allclose(ever - a, o - only, atol=1e-10, rtol=0)
    later = 100.0 * div(ever - a, o)
    delta = later[:, 3] - later[:, 0]
    assert np.isfinite(later).all() and later.min() >= -1e-10 and later.max() <= 100 + 1e-10

    wt = point_weights(d)
    first_other = d["labels"][2].astype(bool)
    also_a = first_other & d["labels"][4].astype(bool)
    line = {"站点": site}
    for j, group in enumerate(BANDS):
        mask = (d["band"] == j) & (wt > 0)
        num, denom = mask & also_a, mask & first_other
        direct = 100.0 * wt[num].sum() / wt[denom].sum()
        np.testing.assert_allclose(direct, later[0, j], atol=1e-10, rtol=0)
        ci = summary(later[:, j])
        line.update(
            {
                group + "首件其他访问": int(denom.sum()),
                group + "其中补加A访问": int(num.sum()),
                group + "加权补加率百分比": later[0, j],
                group + "下界95": ci["下界95"],
                group + "上界95": ci["上界95"],
            }
        )
    line.update({"最慢减最快百分点": delta[0], **summary(delta)})
    return line


def contrasts(meta, rates):
    """用同轮次的条件比例计算入车与顺序两部分，输出表 7 的估计及区间。"""
    row = {
        name: meta[name]
        for name in (
            "站点",
            "范围",
            "合格访问",
            "可比层数",
            "可比访客",
            "可比访问合计",
            "可比加购合计",
        )
    }
    row["连续重看层权重"] = meta["连续重看层权重"]
    gap = rates[:, :, -1] - rates[:, :, 0]
    e, q = rates[:, 7, :], rates[:, 8, :]
    entry = gap[:, 7] * (q[:, 0] + q[:, 3]) / 200
    order = gap[:, 8] * (e[:, 0] + e[:, 3]) / 200
    np.testing.assert_allclose(gap[:, 0] + gap[:, 1], gap[:, 2], atol=1e-10, rtol=0)
    np.testing.assert_allclose(entry + order, gap[:, 3], atol=1e-10, rtol=0)
    results = [(name, gap[:, i]) for i, name in enumerate(MAIN)]
    results.extend(
        [
            ("曾加购A", gap[:, 4]),
            ("只加购其他商品", gap[:, 5]),
            ("是否入车部分", entry),
            ("顺序部分", order),
            ("入车部分减顺序部分", entry - order),
        ]
    )
    for name, arr in results:
        assert np.isfinite(arr).all()
        ci = summary(arr)
        row.update(
            {
                name + "差值百分点": arr[0],
                name + "下界95": ci["下界95"],
                name + "上界95": ci["上界95"],
            }
        )
        if name in MAIN[:2]:
            lo, hi = np.quantile(arr[1:], [0.0125, 0.9875])
            row[name + "两分项同时下界"] = lo
            row[name + "两分项同时上界"] = hi
    row["有效重抽次数"] = len(arr) - 1
    return row


def analyze(site, z, reps=5000):
    beauty = site.startswith("美妆")
    y = z["label"]
    labels = [np.ones_like(y, bool), y == 1, y == 2, y > 0, z["ever"]]
    assert np.all((y != 1) | labels[4]) and np.all(~labels[4] | (y > 0))
    if beauty:
        labels.extend([z["buy"], z["after"], z["remove"]])
    d = dict(
        site=site,
        beauty=beauty,
        user=z["visitor"],
        k=z["lag"],
        t=z["revisit_seconds"],
        cat=z["category"],
        seen=z["seen"],
        cuts=z["cuts"],
        pace=z["pace"],
        band=np.searchsorted(z["cuts"], z["revisit_seconds"]),
        prior=np.searchsorted(z["pace"], z["prior_seconds"]),
        labels=np.stack(labels),
    )
    records = defaultdict(list)
    for scope in SCOPES if beauty else ["主样本", "各档至少五次"]:
        base, rates, names = run(d, scope, records, reps)
        if scope == "主样本":
            records["补加率"].append(followup(site, d, rates, names))
        if beauty:
            records["稳健性"].append(contrasts(base, rates))
    if beauty:
        refined = dict(
            d, prior=np.searchsorted(z["deciles"], z["prior_seconds"]), pace=z["deciles"]
        )
        base, rates, _ = run(refined, "此前用时十档", defaultdict(list), reps)
        records["稳健性"].append(contrasts(base, rates))
    return records
