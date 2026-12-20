"""Five-seed residual comparison and three-seed matched-view analysis."""

import numpy as np
from ..replay import rows, compare, table, check
from ..design import RESULTS

DATA = RESULTS / "paired" / "followup"
S3 = (17, 29, 47)
S5 = S3 + (71, 89)
COHORTS = ("deep", "crack500", "cfd", "edm", "trans")
MODELS = (
    "snake",
    "linknet18",
    "own",
    "shared",
    "mixed",
    "view",
    "scale",
    "mixedview",
    "joint",
    "broadcast",
)


def metrics(z):
    g, p, t = np.moveaxis(z[..., :3], -1, 0)
    ans = [200 * t / (g + p)]
    if z.shape[-1] > 3:
        pairs, correct, seg, rec = np.moveaxis(z[..., 3:], -1, 0)
        ans += [50 * correct / pairs, 100 * rec / seg]
    return np.stack(ans, -1)


def phase(x):
    return x[..., 0, :, :] - x[..., 1, :, :]


def separate(x):
    """Decompose the total scale effect into loss and exposure to extra views."""
    a, b, v, m, s, j = np.moveaxis(x[..., 0], -2, 0)
    return np.stack([((s - v) + (j - m)) / 2, ((v - a) + (m - b)) / 2], -1)


def intervals(u, fun, rng, fam):
    n, arms, k, cols = u.shape
    z = []
    for _ in range(200):
        groups = rng.multinomial(n, np.full(n, 1 / n), size=512)
        seeds = rng.multinomial(k, np.full(k, 1 / k), size=512)
        b = (groups @ u.reshape(n, -1)).reshape(-1, arms, k, cols)
        z.append((fun(metrics(b)) * seeds[..., None]).sum(1) / k)
    return np.quantile(np.concatenate(z), [0.025 / fam, 1 - 0.025 / fam], axis=0)


def dataset(c, arms, seeds, bank):
    road = c not in ("edm", "trans")
    cols = ["gt", "pred", "tp"] + (
        ["pairs", "correct2", "segments", "recovered"] if road else []
    )
    check = ["id", "group", "gt", "pixels"] + (["pairs", "segments"] if road else [])
    for i, a in enumerate(arms):
        for j, s in enumerate(seeds):
            r = bank[a, s]
            keys = [tuple(x[k] for k in check) for x in r]
            if not i and not j:
                master = keys
                u = np.empty((len(r), len(arms), len(seeds), len(cols)))
            assert master == keys
            u[:, i, j, :] = [[int(x[k]) for k in cols] for x in r]
    assert np.all(u[:, :, :, 2] <= np.minimum(u[:, :, :, 1], u[:, :, :, 0]))
    if road:
        assert np.all(u[..., 4] <= 2 * u[..., 3]) and np.all(u[..., 6] <= u[..., 5])
    return u, np.array([x[1] for x in master]), np.array([x[0] for x in master])


def stats(counts):
    eff = []
    by = []
    means = []
    loo = []
    cond = []
    blocks = []
    for ci, c in enumerate(COHORTS):
        road = ci < 3
        names = ["Dice", "Order", "Recovery"] if road else ["Dice"]
        for mode, arms, seeds, fun, fam in [
            ("phase", ("joint", "broadcast"), S5, phase, 11),
            (
                "views",
                ("own", "mixed", "view", "mixedview", "scale", "joint"),
                S3,
                separate,
                4,
            ),
        ]:
            u, groups, ids = dataset(c, arms, seeds, counts[c])
            x = metrics(u.sum(0))
            assert np.all(np.isfinite(x))
            for i, a in enumerate(arms):
                for j, s in enumerate(seeds):
                    by.append(
                        dict(
                            cohort=c,
                            study=mode,
                            arm=a,
                            seed=s,
                            **dict(zip(names, x[i, j])),
                        )
                    )
                means.append(
                    dict(
                        cohort=c,
                        study=mode,
                        arm=a,
                        n=len(ids),
                        seeds=len(seeds),
                        **dict(zip(names, x[i].mean(0))),
                    )
                )
            if mode == "views":
                a, b, v, m, sc, j = x[..., 0]
                np.testing.assert_allclose(
                    separate(x).sum(-1), ((sc - a) + (j - b)) / 2
                )
                for name, val in [
                    ("scale-view", sc - v),
                    ("joint-mixedview", j - m),
                    ("view-own", v - a),
                    ("mixedview-mixed", m - b),
                    ("total", ((sc - a) + (j - b)) / 2),
                ]:
                    cond.append(
                        dict(
                            cohort=c,
                            effect=name,
                            pp=val.mean(),
                            s17=val[0],
                            s29=val[1],
                            s47=val[2],
                        )
                    )
                if road:
                    continue
            effects = names if mode == "phase" else ["loss", "views"]
            dif = fun(x)
            for width in [1] if road else [1, 5, 10, 20]:
                labels = groups if width == 1 else ((ids.astype(int) - 1) // width)
                gs, idx = np.unique(labels, return_inverse=True)
                pool = np.zeros((len(gs),) + u.shape[1:])
                np.add.at(pool, idx, u)
                lo, hi = intervals(
                    pool,
                    fun,
                    np.random.default_rng(
                        720000 + 1000 * ci + 100 * (mode == "views") + width
                    ),
                    fam,
                )
                for k, e in enumerate(effects):
                    r = dif[:, k]
                    row = dict(
                        cohort=c,
                        study=mode,
                        effect=e,
                        pp=r.mean(),
                        lower=lo[k],
                        upper=hi[k],
                        family=fam,
                        draws=102400,
                        groups=len(gs),
                        width=width,
                    )
                    if width == 1:
                        eff.append(
                            dict(
                                row,
                                **{
                                    f"s{s}": (r[j] if j < len(r) else "")
                                    for j, s in enumerate(S5)
                                },
                            )
                        )

                        if mode == "phase":
                            for j, s in enumerate(seeds):
                                loo.append(
                                    dict(
                                        cohort=c,
                                        metric=e,
                                        exclude=s,
                                        pp=np.delete(r, j).mean(),
                                        new_pair=r[-2:].mean(),
                                        first_three=r[:3].mean(),
                                    )
                                )
                    else:
                        blocks.append(row)
    return dict(
        means=means, seeds=by, effects=eff, loo=loo, conditions=cond, blocks=blocks
    )


def survey_table(counts):
    """Pool true, predicted and overlapping foreground pixels before averaging seeds."""
    output = []
    keys = list(rows(DATA / "table10.csv")[0])
    for i, a in enumerate(MODELS):
        values = []
        for c in COHORTS:
            scores = []
            for seed in S3:
                data = counts[c][a, seed]
                g, p, t = [sum(int(r[k]) for r in data) for k in ("gt", "pred", "tp")]
                scores.append([200 * t / (g + p), 100 * t / p, 100 * t / g])
            values.extend(np.mean(scores, axis=0)[: 1 if c in COHORTS[:3] else 3])
        compare(table(10)[i][1:], values)
        output.append(dict(zip(keys, [a] + [f"{v:.2f}" for v in values], strict=True)))
    return output


def verify_expanded(reports, by_run):
    counts = {c: by_run(c) for c in COHORTS}
    for c, n in zip(COHORTS, (236, 200, 118, 593, 312)):
        expected = {(a, s) for a in MODELS for s in S3}
        expected.update((a, s) for a in ("joint", "broadcast") for s in (71, 89))
        if c in COHORTS[:3]:
            expected.update((a, s) for a in ("own_mean", "joint_mean") for s in S3)
        check(set(counts[c]) == expected, c)
        for key, rr in counts[c].items():
            check(len(rr) == n and len({x["id"] for x in rr}) == n, (c, key))
            for r, ref in zip(rr, counts[c]["own", 17], strict=True):
                check(
                    all(r[k] == ref[k] for k in ("id", "gt", "pixels")),
                    (c, key, r["id"]),
                )
                check(0 <= int(r["tp"]) <= min(int(r["gt"]), int(r["pred"])), (c, key))
    computed = stats(counts)
    computed["table10"] = survey_table(counts)
    for name, values in computed.items():
        archived = rows(DATA / (name + ".csv"))
        for x, y in zip(values, archived, strict=True):
            for k, v in y.items():
                actual = x.get(k, "")
                if isinstance(actual, str):
                    check(actual == v, (name, k, actual, v))
                else:
                    check(abs(float(actual) - float(v)) < 1e-9, (name, k, actual, v))
        reports["followup_" + name] = [
            dict.fromkeys(archived[0], "") | r for r in values
        ]
    for i, c in enumerate(COHORTS[:3]):
        values = [
            r[k]
            for r in computed["effects"]
            if r["cohort"] == c
            for k in ("pp", "lower", "upper")
        ]
        compare(table(7)[3 + i][2:], values)
