"""Training-only popularity, matched prior window and penalized logistic fits."""

from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

CLOCK = 3
KNOTS = [0.05, 0.35, 0.65, 0.95]


def linear(x, theta):
    return np.einsum("ij,j->i", x, theta[:-1]) + theta[-1]


def fit(x, y, alpha):
    def objective(theta):
        logits = linear(x, theta)
        errors = expit(logits) - y
        loss = np.sum(np.logaddexp(0, logits) - y * logits)
        penalty = alpha * np.dot(theta[:-1], theta[:-1]) / 2
        grad = np.r_[np.einsum("ij,i->j", x, errors) + alpha * theta[:-1], errors.sum()]
        return loss + penalty, grad

    start = np.zeros(x.shape[1] + 1)
    start[-1] = np.log(y.mean() / (1 - y.mean()))
    result = minimize(
        objective, start, jac=True, method="L-BFGS-B", options={"ftol": 1e-12, "maxiter": 500}
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


FEATURES = [
    "log_training_views_of_A",
    "log_prefix_duration_seconds",
    "view_count_A",
    "log_seconds_since_previous_A",
    "number_distinct_other_products",
    "max_extra_views_of_one_other_product",
]
GROUPS = {"count": [2], "recency": [3], "others": [4, 5]}


def build_features(rows, split):
    values = np.zeros((len(rows), len(FEATURES)), dtype=float)
    times = np.array([r["time"] for r in rows])
    popularity = Counter()
    for tied in np.split(np.arange(len(rows)), np.flatnonzero(np.diff(times)) + 1):
        for i in tied:
            items, ticks = rows[i]["items"], rows[i]["times"]
            a = items[-1]
            counts = Counter(items)
            n_a = counts.pop(a)
            prev_time = next(t for item, t in zip(items[-2::-1], ticks[-2::-1]) if item == a)
            values[i] = [
                np.log1p(popularity[a]),
                np.log1p((ticks[-1] - ticks[0]) / 1000),
                n_a,
                np.log1p((ticks[-1] - prev_time) / 1000),
                len(counts),
                max((v - 1 for v in counts.values()), default=0),
            ]
        for i in tied:
            if split[i] == 0:
                popularity.update(rows[i]["items"])
    return values


def select_and_predict(x, truth, train, val, test):
    candidates = []
    for alpha in (0.1, 1.0, 10.0, 100.0):
        theta = fit(x[train], truth[train].astype(float), alpha)
        z = linear(x[val], theta)
        loss = np.mean(np.logaddexp(0, z) - truth[val] * z)
        candidates.append((float(loss), alpha, theta))
    loss, alpha, theta = min(candidates, key=lambda row: row[0])
    return expit(linear(x[test], theta)), {
        "ridge": alpha,
        "val_log_loss": loss,
        "coef": theta.tolist(),
    }


def adjacent_windows(rows, minimum_earlier_steps):
    records = []
    for i, row in enumerate(rows):
        items, ts = row["items"], row["times"]
        end = len(items) - 1
        lag = items[-2::-1].index(items[-1])
        previous = end - (lag + 1)
        begin = previous - (lag + 1)
        if begin < minimum_earlier_steps:
            continue
        assert items[end] == items[previous] and items[end] not in items[previous + 1 : end]
        preceding = ts[begin] - ts[0]
        prior = ts[previous] - ts[begin]
        revisit = ts[end] - ts[previous]
        prefix = ts[end] - ts[0]
        assert (
            prior > 0 and revisit > 0 and preceding >= 0 and prefix == preceding + prior + revisit
        )
        records.append((i, lag, preceding, prior, revisit, prefix))
    return np.asarray(records, dtype=np.int64).T


def lr_input(x, lag, visible):
    cols = (
        list(range(len(FEATURES))) if visible else [j for j in range(len(FEATURES)) if j != CLOCK]
    )
    groups = (np.minimum(lag[:, None], 8) == np.arange(1, 9)[None, :]).astype(float)
    return np.column_stack([x[:, cols], groups])


def rcs(x, tr):
    """Natural cubic spline on log time, linear beyond the outer knots."""
    knots = np.quantile(x[tr], KNOTS)
    assert np.all(np.diff(knots) > 0)
    tail = knots[-1]

    def basis(t):
        return (np.maximum(x - t, 0) ** 3 - np.maximum(x - tail, 0) ** 3) / (tail - t)

    mat = np.column_stack([np.ones(len(x)), x])
    params = []
    for knot in knots[:-2]:
        z = basis(knot) - basis(knots[-2])
        projection = np.linalg.lstsq(mat[tr], z[tr], rcond=None)[0]
        residual = z - np.einsum("ij,j->i", mat, projection)
        assert np.isfinite(residual).all()
        scale = residual[tr].std()
        assert scale > 1e-9
        mat = np.column_stack([mat, residual / scale])
        params.append(dict(projection=projection.tolist(), scale=float(scale)))
    z = mat[tr, 1:].copy()
    z = (z - z.mean(0)) / z.std(0)
    np.testing.assert_allclose(np.einsum("ij,ik->jk", z, z) / len(z), np.eye(3), atol=1e-10)
    return mat[:, 2:], dict(
        quantiles=KNOTS,
        knots_log=knots.tolist(),
        knots_seconds=np.expm1(knots).tolist(),
        transforms=params,
    )
