"""Remove offsetting changes in first-item probabilities at fixed cart probability."""

import numpy as np

RNG = 20261212


def assert_close(x, y, eps=1e-11):
    np.testing.assert_allclose(x, y, atol=eps, rtol=0)


def make_prob(arm):
    p, q = arm.astype(np.float64).transpose(2, 0, 1)
    assert np.isfinite(arm).all() and (arm > 0).all() and (arm < 1).all()
    return np.stack([1 - p, p * q, p * (1 - q)], axis=0)


def score_vectors(x0, x1, y):
    # Arrays are outcome x seed x visit. No outcomes are used to construct xR.
    assert_close(x0.sum(0), 1.0)
    assert_close(x1.sum(0), 1.0)
    nope, da, db = x1 - x0
    dp = -nope
    opposite = da * db < 0
    gross = abs(da) + abs(db)
    # Each offsetting percentage point has one positive and one negative leg.
    size = np.where(opposite, (gross - abs(dp)) * 0.5, 0.0)
    shift = np.sign(da) * size
    assert_close(size, np.where(opposite, np.minimum(abs(da), abs(db)), 0.0))
    pure = np.stack([np.zeros_like(shift), shift, -shift], axis=0)
    # Primary comparison: undo the matched change with p held at p1.
    xr = x1 - pure
    # Complementary comparison: add that change to model 0 with p held at p0.
    xf = x0 + pure
    for base, pred in [(x1, xr), (x0, xf)]:
        assert (pred > 0).all() and (pred < 1).all()
        assert_close(pred.sum(0), 1.0)
        assert_close(pred[0], base[0])
    assert_close(np.abs(xr[1:] - x0[1:]).sum(0), abs(dp))
    assert_close(da + db, dp)

    def ll(x):
        return -np.log(np.take_along_axis(x, y[None, None, :], axis=0)[0])

    def binary(x):
        return -np.log(np.where(y == 0, x[0], 1 - x[0]))

    def brier(x):
        return np.sum((x - (y[None, None, :] == np.arange(3)[:, None, None])) ** 2, axis=0)

    l0, l1, lr, lf = map(ll, (x0, x1, xr, xf))
    joint = l0 - l1
    g = binary(x0) - binary(x1)
    q = joint - g
    assert_close(q[:, y == 0], 0.0)
    assert_close((lr - l1)[:, y == 0], 0.0)
    assert_close((lr - l1)[~opposite], 0.0)
    assert_close((lr - l1) + (l0 - lr), joint)
    arr = dict(
        n=np.ones_like(da),
        cart=np.broadcast_to(y != 0, da.shape),
        opp=opposite,
        a_up=(da > 0) & opposite,
        a_down=(da < 0) & opposite,
        absA=abs(da),
        absB=abs(db),
        net=abs(dp),
        moved=size,
        gain=joint,
        any=g,
        choice=q,
        undo=lr - l1,
        forward=l0 - lf,
        brier=brier(xr) - brier(x1),
        undo_a=(lr - l1) * (y == 1),
        undo_b=(lr - l1) * (y == 2),
        gain_opp=joint * opposite,
        any_opp=g * opposite,
        choice_opp=q * opposite,
        cart_opp=opposite * (y > 0),
        small_test=opposite * (size >= 0.005),
    )
    return arr, np.stack([x0[1], x0[2], x1[1], x1[2], shift, lr - l1], axis=-1)


def aggregate(parts):
    # Work on sums over visits. Each returned value is resample x fitted seed.
    n = parts["n"]
    o = parts["opp"]
    gross = parts["absA"] + parts["absB"]
    assert (o > 0).all() and (n > o).all() and (gross > 0).all()

    def m(col):
        return parts[col] / n

    fields = dict(
        opposite_pct=100 * o / n,
        up_a_down_b_pct=100 * m("a_up"),
        down_a_up_b_pct=100 * m("a_down"),
        cancellation_pct=200 * parts["moved"] / gross,
        moved_pp=100 * m("moved"),
        gross_pp=100 * gross / n,
        net_pp=100 * m("net"),
        abs_a_pp=100 * m("absA"),
        abs_b_pp=100 * m("absB"),
        at_least_half_pp_pct=100 * m("small_test"),
        joint_gain=1000 * m("gain"),
        any_contribution=1000 * m("any"),
        choice_contribution=1000 * m("choice"),
        choice_minus_any=1000 * (m("choice") - m("any")),
        undo_gain=1000 * m("undo"),
        rest_gain=1000 * (m("gain") - m("undo")),
        add_to_M0_gain=1000 * m("forward"),
        undo_brier_gain=1000 * m("brier"),
        undo_gain_a=1000 * m("undo_a"),
        undo_gain_other=1000 * m("undo_b"),
        undo_per_1000_carts=1000 * parts["undo"] / parts["cart"],
        opposite_joint_contribution=1000 * m("gain_opp"),
        opposite_any_contribution=1000 * m("any_opp"),
        opposite_choice_contribution=1000 * m("choice_opp"),
        opposite_choice_minus_any=1000 * (m("choice_opp") - m("any_opp")),
        opposite_joint_conditional=1000 * parts["gain_opp"] / o,
        opposite_choice_per_1000_carts=1000 * parts["choice_opp"] / parts["cart_opp"],
        remainder_joint_contribution=1000 * (m("gain") - m("gain_opp")),
        remainder_joint_conditional=1000 * (parts["gain"] - parts["gain_opp"]) / (n - o),
    )
    assert_close(fields["undo_gain"], fields["undo_gain_a"] + fields["undo_gain_other"])
    assert_close(fields["cancellation_pct"], 100 * (1 - parts["net"] / gross))
    assert_close(fields["opposite_pct"], fields["up_a_down_b_pct"] + fields["down_a_up_b_pct"])
    return fields


def bootstrap(arr, users, B):
    # Multiplicities on visitors apply to all of their visits. Draw zero is
    # the original sample. All draws are paired across the two models.
    uniq, inv = np.unique(users, return_inverse=True)
    n = len(uniq)
    shape = (len(arr), arr["n"].shape[0])
    values = np.stack(list(arr.values()), axis=0).reshape(-1, len(users)).T
    by_visitor = np.zeros((n, values.shape[1]))
    np.add.at(by_visitor, inv, values)
    totals = np.empty((B + 1, *shape))
    totals[0] = values.sum(axis=0).reshape(shape)
    rng = np.random.default_rng(RNG)
    prob = np.full(n, 1 / n)
    for i in range(1, B + 1, 128):
        howmany = min(128, B + 1 - i)
        h = rng.multinomial(n, prob, size=howmany)
        totals[i : i + howmany] = np.einsum(
            "iu,uj->ij", h.astype(float), by_visitor, optimize=False
        ).reshape(howmany, *shape)
    return aggregate(dict(zip(arr, totals.transpose(1, 0, 2))))


def compare(site, z, reps=5000):
    rows = []
    y, visitor = z["label"], z["visitor"]
    for key in ("tf", "lr"):
        m0, m1 = [make_prob(z[key + "_" + a]) for a in ("without", "with")]
        arr, _ = score_vectors(m0, m1, y)
        estimates = bootstrap(arr, visitor, reps)
        row = dict(
            site=site,
            model=key,
            visits=len(y),
            visitors=len(np.unique(visitor)),
            carts=int(sum(y != 0)),
            draws=reps,
        )
        for metric, x in estimates.items():
            val = x.mean(1)
            assert np.isfinite(val).all()
            row[metric] = val[0]
            row[metric + "_lo95"], row[metric + "_hi95"] = np.quantile(val[1:], [0.025, 0.975])
        rows.append(row)
    return rows
