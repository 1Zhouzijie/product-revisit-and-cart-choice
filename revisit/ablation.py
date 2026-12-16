"""Rolling Retailrocket experiments. These use ordinary, unrestricted ROC AUC."""

import numpy as np

from .cohort import make_split
from .models import GROUPS, build_features, select_and_predict


class BinaryMetrics:
    """Cache the rankings; keep ties together for both AP and ROC AUC."""

    def __init__(self, labels, probabilities, visitor_indices):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        if probabilities.shape != labels.shape or not np.isfinite(probabilities).all():
            raise ValueError("Prediction vector has wrong shape or nonfinite values")
        if (probabilities < 0).any() or (probabilities > 1).any():
            raise ValueError("Predictions must be probabilities")
        order = np.argsort(-probabilities, kind="stable")
        self.truth = labels[order].astype(np.float64)
        self.visitors = visitor_indices[order]
        descending = probabilities[order]
        self.ends = np.r_[np.flatnonzero(descending[:-1] != descending[1:]), len(labels) - 1]
        clipped = np.clip(descending, 1e-15, 1.0 - 1e-15)
        self.nll = -np.where(self.truth, np.log(clipped), np.log1p(-clipped))

    def score(self, visitor_weights):
        weights = visitor_weights[self.visitors]
        tp = np.cumsum(weights * self.truth)[self.ends]
        cumulative = np.cumsum(weights)[self.ends]
        fp = cumulative - tp
        positives, negatives = tp[-1], fp[-1]
        if min(positives, negatives) == 0:
            return np.full(3, np.nan)
        new_tp = np.diff(tp, prepend=0.0)
        precision = np.divide(tp, cumulative, out=np.zeros_like(tp), where=cumulative > 0)
        ap = np.sum(new_tp * precision) / positives
        # Each newly reached negative gets credit for preceding positives and half of ties.
        new_fp = np.diff(fp, prepend=0.0)
        auc = np.sum(new_fp * (tp - new_tp / 2)) / (positives * negatives)
        nll = np.sum(weights * self.nll) / cumulative[-1]
        return np.array([ap, auc, nll])


SEED = 240617
TASKS = {"any": "是否加购", "choice": "已加购时首件是否为A"}
DROPS = {"full": [], "count": [2], "recency": [3], "breadth": [4], "repeat": [5], "others": [4, 5]}
NAMES = dict(
    full="不删除",
    count="A的浏览次数",
    recency="回访秒数",
    breadth="其他商品种数",
    repeat="其他商品重复次数",
    others="其他商品种数与重复次数",
)
COLUMNS = {k: [i for i in range(6) if i not in v] for k, v in DROPS.items()}
assert all(DROPS[g] == cols for g, cols in GROUPS.items())


def interval(key, values, comparisons=1):
    """Row zero is the unweighted statistic. All subsequent rows are resamples."""
    assert len(values) > 1 and np.isfinite(values).all()
    q = 2.5 / comparisons
    lo, hi = np.percentile(values[1:], [q, 100 - q])
    return {key: values[0], key + "_下界95": lo, key + "_上界95": hi}


def make_window(window, rows, saved_split):
    if window == 8:
        return "最后20%", saved_split
    a, b, c = [len(rows) * j // 10 for j in (window - 1, window, window + 1)]
    split = np.repeat(np.arange(3, dtype=np.int8), [a, b - a, c - b])
    maturity = np.array([r["end_time"] + 30 * 60_000 for r in rows[:c]])
    for stage, cut in enumerate([a, b, c]):
        split[(split == stage) & (maturity >= rows[cut]["time"])] = -1
    return f"{10 * window}%–{10 * window + 10}%", split


def fit_window(rows, split, y, user):
    v = build_features(rows[: len(split)], split)
    center = v[split == 0].mean(axis=0)
    sd = v[split == 0].std(axis=0).clip(1e-6)
    x = (v - center) / sd
    summary = {"train_mean": center.tolist(), "train_sd": sd.tolist()}
    predictions = {"split": split}
    for t in TASKS:
        eligible = np.ones(len(split), bool) if t == "any" else y != 0
        target = y != 0 if t == "any" else y == 1
        ix = [np.flatnonzero((split == s) & eligible) for s in range(3)]
        test = ix[-1]
        summary[t] = {
            "sizes": list(map(len, ix)),
            "n_users": len(np.unique(user[test])),
            "positives": int(target[test].sum()),
            "models": {},
        }
        predictions[t + "_index"] = test
        predictions[t + "_y"] = target[test]
        predictions[t + "_user"] = user[test]
        for k, cols in COLUMNS.items():
            p, fit = select_and_predict(x[:, cols], target, *ix)
            assert ((0 < p) & (p < 1)).all()
            predictions[t + "_" + k] = p
            summary[t]["models"][k] = fit
    return summary, predictions


def bootstrap(pred, t, B):
    uid, visitor = np.unique(pred[t + "_user"], return_inverse=True)
    y = pred[t + "_y"]
    calc = [BinaryMetrics(y, pred[t + "_" + k], visitor) for k in DROPS]
    out = np.empty((B + 1, len(calc), 2))
    if t == "any":
        # Conditional log losses summed over cart visits, divided by ALL visits.
        # This equals the resampled cart rate times the resampled conditional mean.
        assert np.array_equal(pred["any_index"][y], pred["choice_index"])
        cart_y = pred["choice_y"][:, None]
        cart_p = np.column_stack([pred["choice_" + k] for k in DROPS])
        losses = -np.where(cart_y, np.log(cart_p), np.log1p(-cart_p))
        scaled = np.empty((B + 1, len(calc)))
        rates = np.empty(B + 1)
    rng = np.random.default_rng(SEED)
    for j in range(B + 1):
        w = (
            np.bincount(rng.integers(len(uid), size=len(uid)), minlength=len(uid))
            if j
            else np.ones(len(uid))
        )
        for k, scorer in enumerate(calc):
            out[j, k] = scorer.score(w)[1:]
        if t == "any":
            wt = w[visitor]
            rates[j] = wt[y].sum() / wt.sum()
            scaled[j] = wt[y] @ losses / wt.sum()
    if t == "any":
        return out, scaled, rates
    return out


def ablate(rows, reps=5000):
    y = np.array([r["label"] for r in rows])
    user = np.array([r["user"] for r in rows])
    saved_split = make_split(rows)
    scores = []
    tested = set()
    for window in [8, 4, 5, 6]:
        label, split = make_window(window, rows, saved_split)
        det, p = fit_window(rows, split, y[: len(split)], user[: len(split)])
        assert tested.isdisjoint(p["any_index"])
        tested.update(p["any_index"])
        choice = bootstrap(p, "choice", reps)
        overall, scaled, rates = bootstrap(p, "any", reps)
        np.testing.assert_allclose(scaled[0], choice[0, :, 1] * rates[0], atol=1e-13)
        for task, metric in [("any", overall), ("choice", choice)]:
            train, val, test = det[task]["sizes"]
            base = {
                "时段": label,
                "任务": TASKS[task],
                "训练": train,
                "验证": val,
                "测试": test,
                "正例": det[task]["positives"],
                "访客": det[task]["n_users"],
            }
            for j, k in enumerate(DROPS):
                auc = metric[:, 0, 0] - metric[:, j, 0]
                loss = metric[:, j, 1] - metric[:, 0, 1]
                scores.append(
                    {
                        **base,
                        "删除": NAMES[k],
                        "正则": det[task]["models"][k]["ridge"],
                        "AUC": metric[0, j, 0],
                        **interval("AUC降幅", auc),
                        "对数损失": metric[0, j, 1],
                        **interval("对数损失增加", loss),
                    }
                )
    return scores
