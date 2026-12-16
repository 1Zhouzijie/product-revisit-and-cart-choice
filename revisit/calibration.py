"""Compare model-implied and observed fastest-to-slowest contrasts."""

import numpy as np

SEED = 20261212
SEEDS = (17, 41, 89)
MODELS = {"tf": "Transformer", "lr": "逻辑回归"}
GROUPS = ("最快", "较快", "较慢", "最慢")
EVENTS = ("首件是A", "首件是其他商品", "加购任意商品", "已加购时首件是A")


def estimate(record, key, samples):
    assert samples.ndim == 1 and np.isfinite(samples).all()
    lower, upper = np.quantile(samples[1:], (0.025, 0.975))
    record[key] = float(samples[0])
    record[key + "下界95"] = float(lower)
    record[key + "上界95"] = float(upper)


def estimate_rates(user, k, t, prev, tc, pc, signals, B):
    bands = np.searchsorted(tc, t, side="left")
    pace = np.searchsorted(pc, prev, side="left")
    users, inv = np.unique(user, return_inverse=True)
    strata, s = np.unique(np.column_stack((k, pace)), axis=0, return_inverse=True)
    nstrata = len(strata)
    code = s * 4 + bands
    counts = np.bincount(code, minlength=4 * nstrata).reshape(-1, 4)
    common = np.all(counts > 0, axis=1)
    sizes = counts[common].sum(axis=0)
    # Signals are never filtered by cart status. Recompute stratum weights
    # from each bootstrap draw, allowing terms to drop out of common support.
    flat = signals.reshape(len(t), -1)
    masks = [bands == j for j in range(4)]
    flat_bands = [np.ascontiguousarray(flat[m]) for m in masks]
    rates = np.empty((B + 1, 4, signals.shape[1], 4))
    rng = np.random.default_rng(SEED)
    for start in range(0, B + 1, 64):
        end = min(start + 64, B + 1)
        w = np.empty((end - start, len(t)))
        for i in range(start, end):
            if i == 0:
                w[i - start] = 1.0
            else:
                sampled = rng.integers(len(users), size=len(users))
                w[i - start] = np.bincount(sampled, minlength=len(users))[inv]
        bycell = np.stack([np.bincount(code, weights=row, minlength=4 * nstrata) for row in w])
        n = bycell.reshape(len(w), nstrata, 4)
        keep = np.all(n > 0, axis=2)
        wt = keep / (1 / np.maximum(n, 1)).sum(axis=2)
        assert np.all(wt.sum(axis=1) > 0)
        wt /= wt.sum(axis=1, keepdims=True)
        w *= wt[:, s] / np.maximum(bycell[:, code], 1)
        for j, m in enumerate(masks):
            v = np.ascontiguousarray(w[:, m])
            np.testing.assert_allclose(v.sum(axis=1), 1.0, rtol=0, atol=1e-12)
            agg = np.einsum("ij,jk->ik", v, flat_bands[j], optimize=False)
            rates[start:end, j, :, :3] = agg.reshape(end - start, -1, 3) * 100
    assert (rates[..., 2] > 0).all()
    # Conditional rates are computed *after* pooling. The denominator is
    # P(cart) for the same model version, seed, time band and bootstrap draw.
    rates[..., 3] = 100 * rates[..., 0] / rates[..., 2]
    assert np.isfinite(rates).all() and (rates >= 0).all() and (rates <= 100 + 1e-10).all()
    np.testing.assert_allclose(rates[..., 0] + rates[..., 1], rates[..., 2], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        rates[..., 3] * rates[..., 2] / 100, rates[..., 0], atol=1e-10, rtol=0
    )
    # Independent check of observed and model point estimates via cell means.
    fixed = 1 / (1 / counts[common]).sum(axis=1)
    fixed /= fixed.sum()
    means = np.array(
        [[signals[code == 4 * i + j].mean(axis=0) for j in range(4)] for i in np.where(common)[0]]
    )
    raw = 100 * np.einsum("i,ijkl->jkl", fixed, means, optimize=False)
    np.testing.assert_allclose(raw, rates[0, :, :, :3], rtol=0, atol=1e-10)
    return rates, sizes, int(common.sum()), float(np.abs(raw - rates[0, :, :, :3]).max())


def compare(site, z, reps=5000):
    B = reps
    user, k, t, prev, y, tc, pc = [
        z[key]
        for key in ("visitor", "lag", "revisit_seconds", "prior_seconds", "label", "cuts", "pace")
    ]
    events = [np.column_stack((y == 1, y == 2, y != 0)).astype(float)]
    models = {}
    np.testing.assert_array_equal(z["seeds"], SEEDS)
    for key in MODELS:
        arms = []
        for arm in ("without", "with"):
            pair = z[f"{key}_{arm}"].astype(float)
            assert pair.shape == (3 if key == "tf" else 1, len(y), 2)
            assert np.all((pair > 0) & (pair < 1))
            p, q = pair.transpose(2, 0, 1)
            arms.append(slice(len(events), len(events) + len(pair)))
            events.extend(np.stack((p * q, p * (1 - q), p), axis=-1))
        models[key] = arms
    rates, sizes, shared, maxerr = estimate_rates(
        user, k, t, prev, tc, pc, np.stack(events, axis=1), B
    )
    delta = rates[:, 3] - rates[:, 0]
    np.testing.assert_allclose(delta[..., 0] + delta[..., 1], delta[..., 2], atol=1e-10, rtol=0)
    observed = delta[:, 0, :]
    rows = []
    for key, arms in models.items():
        m0, m1 = [delta[:, a, :] for a in arms]
        error0, error1 = [np.abs(m - observed[:, None, :]) for m in (m0, m1)]
        for j, event in enumerate(EVENTS):
            row = dict(
                站点=site,
                模型=MODELS[key],
                指标=event,
                快组可比访问=int(sizes[0]),
                慢组可比访问=int(sizes[3]),
                可比层数=shared,
                访客重抽次数=B,
            )
            for pos, g in enumerate(GROUPS):
                row[g + "组可比访问"] = int(sizes[pos])
            for name, arm in zip(("实际", "M0", "M1"), (slice(0, 1), *arms)):
                for pos, g in enumerate(GROUPS):
                    estimate(row, name + g + "组百分比", rates[:, pos, arm, j].mean(axis=1))
                for i, tag in [(0, "快"), (3, "慢")]:
                    row[name + tag + "组百分比"] = row[name + GROUPS[i] + "组百分比"]
            estimate(row, "实际慢减快", observed[:, j])
            estimate(row, "M0慢减快", m0[:, :, j].mean(axis=1))
            estimate(row, "M1慢减快", m1[:, :, j].mean(axis=1))
            estimate(row, "M1减M0", (m1 - m0)[:, :, j].mean(axis=1))
            estimate(row, "M0绝对误差", error0[:, :, j].mean(axis=1))
            estimate(row, "M1绝对误差", error1[:, :, j].mean(axis=1))
            estimate(row, "绝对误差缩小", (error0 - error1)[:, :, j].mean(axis=1))
            rows.append(row)
    return rows
