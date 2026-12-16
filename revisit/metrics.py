"""Exact-step AUC and joint log loss with paired visitor-cluster bootstrap."""

import numpy as np

SEEDS = (17, 41, 89)
MODELS = {"tf": "Transformer（联合选轮）", "lr": "逻辑回归"}
REPS, BOOT_SEED = 5000, 20261212
BLOCK = 64


class StepAUC:
    """Index the negative scores for each positive, by exact click count.

    Cache tie boundaries so repeated draws only need cumulative weights.
    A pair is sampled from the union of eligible pairs across steps.
    """

    def __init__(self, steps, target, score, eligible):
        parts = []
        offset = 0
        for k in np.unique(steps[eligible]):
            group = eligible & (steps == k)
            pos = np.flatnonzero(group & target)
            neg = np.flatnonzero(group & ~target)
            if not pos.size or not neg.size:
                continue
            neg = neg[np.argsort(score[neg], kind="stable")]
            left = np.searchsorted(score[neg], score[pos], side="left")
            right = np.searchsorted(score[neg], score[pos], side="right")
            start = np.full(len(pos), offset, dtype=np.int64)
            parts.append((pos, neg, offset + left, offset + right, start, start + len(neg)))
            offset += len(neg)
        if not parts:
            raise ValueError("No step contains both a positive and a negative visit")
        self.pos, self.neg, self.left, self.right, self.start, self.stop = (
            np.concatenate(arrays) for arrays in zip(*parts)
        )
        self.tied = not np.array_equal(self.left, self.right)
        self.pairs = int((self.stop - self.start).sum())

    def __call__(self, weights):
        # Shape (visits, draws), one multiplicity per visitor shared across visits.
        cumulative = np.empty((len(self.neg) + 1, weights.shape[1]))
        cumulative[0] = 0
        np.cumsum(weights[self.neg], axis=0, out=cumulative[1:])
        below = cumulative[self.left]
        if self.tied:
            below = (below + cumulative[self.right]) * 0.5
        base, w = cumulative[self.start], weights[self.pos]
        good = (w * (below - base)).sum(axis=0)
        count = (w * (cumulative[self.stop] - base)).sum(axis=0)
        return np.divide(good, count, out=np.full_like(good, np.nan), where=count > 0)


def evaluate(data, reps=REPS):
    """Return every seed's metrics. Row zero is the unresampled test set."""
    y, users, lag = (data[name] for name in ("label", "visitor", "lag"))
    n = len(y)
    assert y.shape == users.shape == lag.shape == data["index"].shape == (n,)
    assert np.unique(data["index"]).size == n and np.isin(y, [0, 1, 2]).all()
    assert np.all(lag >= 0) and np.all(lag == lag.astype(int))
    np.testing.assert_array_equal(data["seeds"], SEEDS)
    all_visits = np.ones(n, dtype=bool)
    cart, first = y > 0, y == 1
    blocks, arms = [], {}
    for model in MODELS:
        if model + "_without" not in data:
            continue
        indexes = []
        for arm in ("without", "with"):
            p = data[f"{model}_{arm}"].astype(float)
            assert p.shape == (1 if model == "lr" else len(SEEDS), n, 2)
            assert ((p > 0) & (p < 1)).all()
            indexes.append(np.arange(len(blocks), len(blocks) + len(p)))
            blocks.extend(p)
        arms[model] = indexes
    g, q = np.stack(blocks).transpose(2, 1, 0)  # n visits by model/arm/seed
    any_loss = -np.where(cart[:, None], np.log(g), np.log1p(-g))
    # Non-cart sessions contribute zero to the choice term, not a negative label.
    choice = -np.where(first[:, None], np.log(q), np.log1p(-q))
    choice[~cart] = 0
    three = np.stack([1 - g, g * q, g * (1 - q)], axis=1)
    np.testing.assert_allclose(three.sum(axis=1), 1.0, atol=1e-12, rtol=0)
    joint = -np.log(three[np.arange(n), y.astype(int)])
    np.testing.assert_allclose(any_loss + choice, joint, atol=1e-12, rtol=0)
    columns = np.ascontiguousarray(np.column_stack((all_visits, cart, any_loss, choice, joint)))
    rankers = {
        "any_auc": [StepAUC(lag, cart, p, all_visits) for p in g.T],
        "choice_auc": [StepAUC(lag, first, p, cart) for p in q.T],
    }
    tasks = {}
    for key, mask, target in (("any", all_visits, cart), ("choice", cart, first)):
        tasks[key] = dict(
            visits=int(mask.sum()),
            visitors=len(np.unique(users[mask])),
            positives=int(target[mask].sum()),
            pairs=rankers[key + "_auc"][0].pairs,
        )
    metrics = {
        key: np.empty((1 + reps, len(blocks)))
        for key in (
            "any_auc",
            "choice_auc",
            "any_loss",
            "choice_loss",
            "choice_weighted",
            "joint_loss",
        )
    }
    population, inv = np.unique(users, return_inverse=True)
    rng = np.random.default_rng(BOOT_SEED)
    chances = np.full(len(population), 1 / len(population))
    for start in range(0, 1 + reps, BLOCK):
        stop = min(start + BLOCK, 1 + reps)
        counts = rng.multinomial(len(population), chances, size=stop - start - int(start == 0))
        if start == 0:
            counts = np.vstack([np.ones(len(population), dtype=int), counts])
        w = np.ascontiguousarray(counts[:, inv].T, dtype=float)
        totals = np.einsum("ij,ik->jk", w, columns, optimize=False)
        visits, carts = totals[:, :1], totals[:, 1:2]
        assert (carts > 0).all()
        a, c, j = np.split(totals[:, 2:], 3, axis=1)
        sl = slice(start, stop)
        metrics["any_loss"][sl] = a / visits
        metrics["choice_loss"][sl] = c / carts
        metrics["choice_weighted"][sl] = (carts / visits) * metrics["choice_loss"][sl]
        metrics["joint_loss"][sl] = j / visits
        for key, plans in rankers.items():
            metrics[key][sl] = np.stack([plan(w) for plan in plans], axis=1)
    np.testing.assert_allclose(
        metrics["any_loss"] + metrics["choice_weighted"], metrics["joint_loss"], atol=1e-12, rtol=0
    )
    return metrics, arms, tasks


def estimate(row, key, values):
    # All point estimates and paired differences use the same test resamples.
    if not np.isfinite(values).all():
        raise ValueError(f"{key}: a bootstrap draw has an undefined score")
    row[key] = float(values[0])
    row[key + "_lo95"], row[key + "_hi95"] = np.quantile(values[1:], [0.025, 0.975])


def tables(site, data, reps=REPS):
    metrics, arms, tasks = evaluate(data, reps)
    scores, decompositions, seeds = [], [], []
    for model, (pre, post) in arms.items():
        common = dict(
            site=site,
            model=MODELS[model],
            seed_count=len(pre),
            draws=reps,
            bootstrap_seed=BOOT_SEED,
        )
        individual = [
            dict(site=site, model=MODELS[model], seed=seed)
            for seed in (SEEDS if model != "lr" else ("",))
        ]
        gains = {}
        for name, a in metrics.items():
            b, v = a[:, pre], a[:, post]
            gain = (v - b) if name.endswith("auc") else (b - v)
            gains[name] = gain.mean(axis=1)
            for i, record in enumerate(individual):
                record[name + "_without"] = b[0, i]
                record[name + "_with"] = v[0, i]
                record[name + "_gain"] = gain[0, i]
        for record in individual:
            record["choice_minus_any"] = record["choice_weighted_gain"] - record["any_loss_gain"]
        seeds.extend(individual)
        for task, title in (("any", "是否加购"), ("choice", "已加购时首件是否为A")):
            row = dict(**common, task=title, **tasks[task])
            for metric, key in (("auc", "exact_step_auc"), ("loss", "log_loss")):
                name = task + "_" + metric
                row[key + "_without"] = metrics[name][0, pre].mean()
                row[key + "_with"] = metrics[name][0, post].mean()
                estimate(row, key + "_gain", gains[name])
            scores.append(row)
        row = dict(
            **common,
            visits=tasks["any"]["visits"],
            carts=tasks["choice"]["visits"],
            cart_rate=tasks["choice"]["visits"] / tasks["any"]["visits"],
            joint_loss_without=metrics["joint_loss"][0, pre].mean(),
            joint_loss_with=metrics["joint_loss"][0, post].mean(),
        )
        np.testing.assert_allclose(
            gains["joint_loss"], gains["any_loss"] + gains["choice_weighted"], atol=1e-12, rtol=0
        )
        estimate(row, "joint_gain", gains["joint_loss"])
        estimate(row, "any_contribution", gains["any_loss"])
        estimate(row, "choice_contribution", gains["choice_weighted"])
        estimate(row, "choice_minus_any", gains["choice_weighted"] - gains["any_loss"])
        decompositions.append(row)
    return scores, decompositions, seeds
