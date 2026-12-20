"""Reconstruct the end-to-end part of Table 7, Table 10, and Figure 8 contrasts."""

from collections import defaultdict
import numpy as np
from ..design import SEEDS, ROADS, RESULTS
from ..replay import rows, compare, table, check

DATA = RESULTS / "paired"


def by_run(cohort):
    grouped = defaultdict(list)
    for r in rows(DATA / "counts" / f"{cohort}.csv"):
        grouped[r["arm"], int(r["seed"])].append(r)
    return grouped


ALL = ("own", "shared", "mixed", "scale", "joint", "broadcast")
COMP = ("linknet18", "snake")
M = ("Dice", "Precision", "Recall", "Fpr", "Order", "Recovery", "Thin", "BoundaryF1")
keys = [
    "gt",
    "pred",
    "tp",
    "pixels",
    "pairs",
    "correct2",
    "segments",
    "recovered",
    "thin",
    "hits",
    "nb",
    "pred_b",
    "bhit",
    "phit",
]


def metrics(q):
    gt, p, t, pixels, *extra = np.moveaxis(q, -1, 0)
    ans = [
        200 * t / (gt + p),
        100 * t / np.maximum(p, 1),
        100 * t / gt,
        100 * (p - t) / (pixels - gt),
    ]
    if extra:
        pair, correct, seg, rec, thin, hits, nb, npred, bh, ph = extra
        bp = ph / np.maximum(npred, 1)
        br = bh / nb
        ans += [
            50 * correct / pair,
            100 * rec / seg,
            100 * hits / thin,
            200 * bp * br / np.maximum(bp + br, 1.0e-30),
        ]
    return np.stack(ans, -1)


def calculate():
    means = []
    seeds = []
    contrasts = []
    pairwise = []
    for ci, c in enumerate(ROADS + ("edm", "trans")):
        road = c in ROADS
        arms = ALL + (
            ("own_mean", "joint_mean") if road else COMP if c == "trans" else ()
        )
        cols = keys if road else keys[:4]
        bank_rows = by_run(c)
        if set(bank_rows) != {(a, s) for a in arms for s in SEEDS}:
            raise ValueError(c)
        for ai, a in enumerate(arms):
            for si, s in enumerate(SEEDS):
                rr = bank_rows[a, s]
                if ai == si == 0:
                    master = rr
                    groups = sorted(set(r["group"] for r in rr))
                    n = len(groups)
                    gi = [groups.index(r["group"]) for r in rr]
                    raw = np.empty((len(rr), len(arms), 3, len(cols)), dtype=float)
                fixed = ["id", "group", "gt", "pixels"] + (
                    ["pairs", "segments", "thin", "nb"] if road else []
                )
                assert len(master) == len(rr) and all(
                    r[k] == p[k] for r, p in zip(rr, master) for k in fixed
                )
                raw[:, ai, si, :] = [[int(r[k]) for k in cols] for r in rr]
        assert np.all(
            (raw[:, :, :, 2] <= raw[:, :, :, 0]) & (raw[:, :, :, 2] <= raw[:, :, :, 1])
        )
        x = metrics(raw.sum(0))
        assert np.isfinite(x).all()
        names = M[: x.shape[-1]]
        for ai, a in enumerate(arms):
            res = x[ai]
            means.append(
                dict(
                    cohort=c,
                    arm=a,
                    images=len(rr),
                    groups=n,
                    **dict(zip(names, res.mean(0))),
                    missed_images=float(np.mean((raw[:, ai, :, 2] == 0).sum(0))),
                )
            )
            for si, s in enumerate(SEEDS):
                seeds.append(dict(cohort=c, arm=a, seed=s, **dict(zip(names, res[si]))))
        for a, b in [
            ("joint", "broadcast"),
            ("joint", "own"),
            ("scale", "own"),
            ("mixed", "own"),
            ("own", "shared"),
        ] + ([("own", "own_mean"), ("joint", "joint_mean")] if road else []):
            fg, pp, hit = np.moveaxis(raw[:, :, :, :3], -1, 0)
            arr = 200 * hit / np.maximum(fg + pp, 1)
            change = (arr[:, arms.index(a)] - arr[:, arms.index(b)]).mean(1)
            pairwise.append(
                dict(
                    cohort=c,
                    delta=a + "-" + b,
                    images=len(rr),
                    mean=change.mean(),
                    median=np.median(change),
                    wins=int((change > 1e-8).sum()),
                    ties=int((abs(change) <= 1e-8).sum()),
                    losses=int((change < -1e-8).sum()),
                )
            )
        # Pair all treatments with exactly the same sampled parents/frames and training seeds.
        if road:

            def diff(m):
                return (m[..., 4, :, :] - m[..., 5, :, :])[..., [0, 1, 2]]

            factors = ["joint-broadcast"] * 3
            endpoints = ["Dice", "Order", "Recovery"]
        else:

            def diff(m):
                q = m[..., 0]
                return np.stack(
                    [
                        q[..., 4, :] - q[..., 0, :],
                        (q[..., 3, :] - q[..., 0, :] + q[..., 4, :] - q[..., 2, :]) / 2,
                        q[..., 4, :] - q[..., 5, :],
                    ],
                    -1,
                )

            factors = ["joint-own", "scale_effect", "joint-broadcast"]
            endpoints = ["Dice"] * 3
        data = raw[:, :6, :, :3] if not road else raw[:, :6, :, [0, 1, 2, 4, 5, 6, 7]]
        bank = np.zeros((n,) + data.shape[1:], float)
        np.add.at(bank, gi, data)

        def primary(arr):
            g, p, t, *extra = np.moveaxis(arr, -1, 0)
            v = [200 * t / (g + p)]
            if road:
                pairs, corr, sg, rec = extra
                v += [50 * corr / pairs, 100 * rec / sg]
            return diff(np.stack(v, -1))

        rawdiff = primary(bank.sum(0))
        if road:
            np.testing.assert_allclose(rawdiff, (x[4] - x[5])[:, [0, 4, 5]])
        draws = []
        rng = np.random.default_rng(710050 + ci)
        for i in range(200):
            samples = rng.multinomial(n, np.full(n, 1 / n), size=512)
            weights = rng.multinomial(3, np.full(3, 1 / 3), size=512)
            totals = (samples @ bank.reshape(n, -1)).reshape((512,) + bank.shape[1:])
            draws.append((primary(totals) * weights[..., None]).sum(1) / 3)
        draws = np.concatenate(draws)
        family = 3 if c == "trans" else 12
        assert np.isfinite(draws).all()
        lo, hi = np.quantile(draws, [0.025 / family, 1 - 0.025 / family], axis=0)
        for i, (a, m) in enumerate(zip(factors, endpoints)):
            v = rawdiff[:, i]
            contrasts.append(
                dict(
                    cohort=c,
                    effect=a,
                    metric=m,
                    pp=v.mean(),
                    lower=lo[i],
                    upper=hi[i],
                    s17=v[0],
                    s29=v[1],
                    s47=v[2],
                    draws=len(draws),
                    family=family,
                )
            )

    assert len(contrasts) == 15
    return dict(means=means, per_seed=seeds, effects=contrasts, image_check=pairwise)


def sensitivity(effects):
    """Post hoc ID blocks keep excluded IDs in their original positions."""
    summary = []
    for ci, c in enumerate(("edm", "trans")):
        grouped = by_run(c)
        for ai, arm in enumerate(ALL):
            for si, s in enumerate(SEEDS):
                rr = grouped[arm, s]
                ids = np.array([int(r["id"]) for r in rr])
                if ai == si == 0:
                    assert np.all(np.diff(ids) > 0)
                    data = np.zeros((len(ids), 6, 3, 3))
                    master = ids
                assert np.array_equal(master, ids)
                data[:, ai, si, :] = [
                    [int(r[k]) for k in ("gt", "pred", "tp")] for r in rr
                ]

        # Sum native counts within blocks before drawing intact sets of IDs.
        def contrast(d):
            z = 200 * d[..., 2] / (d[..., 0] + d[..., 1])
            own, shared, mixed, scale, joint, broadcast = np.moveaxis(z, -2, 0)
            return np.stack(
                [joint - own, ((scale - own) + (joint - mixed)) / 2, joint - broadcast],
                -1,
            )

        raw = contrast(data.sum(0)).mean(0)
        for width in (5, 10, 20):
            v, ix = np.unique((master - 1) // width, return_inverse=True)
            g = len(v)
            pool = np.zeros((g, 6, 3, 3))
            np.add.at(pool, ix, data)
            rng = np.random.default_rng(712050 + 100 * ci + width)
            arr = []
            for j in range(200):
                w = rng.multinomial(g, np.full(g, 1 / g), size=512)
                q = rng.multinomial(3, np.full(3, 1 / 3), size=512)
                res = (w @ pool.reshape(g, -1)).reshape(-1, 6, 3, 3)
                arr.append((contrast(res) * q[..., None]).sum(1) / 3)
            reps = np.concatenate(arr)
            fact = 12 if c == "edm" else 3
            lo, hi = np.quantile(reps, [0.025 / fact, 1 - 0.025 / fact], axis=0)
            for h, a in enumerate(("joint-own", "scale_effect", "joint-broadcast")):
                original = next(
                    r for r in effects if r["effect"] == a and r["cohort"] == c
                )
                np.testing.assert_allclose(raw[h], float(original["pp"]))
                summary.append(
                    dict(
                        cohort=c,
                        block_width=width,
                        blocks=g,
                        effect=a,
                        pp=raw[h],
                        lower=lo[h],
                        upper=hi[h],
                        draws=len(reps),
                        family=fact,
                    )
                )
    return summary


def verify_fits():
    logs = defaultdict(list)
    for r in rows(DATA / "training.csv"):
        logs[r["arm"], int(r["seed"])].append(r)
    fits = rows(DATA / "fits.csv")
    expected = {(a, s) for a in ALL for s in SEEDS}
    check(len(fits) == 18 and set(logs) == expected, "Incomplete paired runs")
    adapter = {(r["arm"], int(r["seed"])): r for r in rows(DATA / "adapter.csv")}
    check(len(adapter) == 12, "Expected twelve validation replays")
    for f in fits:
        a, s = f["arm"], int(f["seed"])
        expected.remove((a, s))
        run = logs[a, s]
        check(
            len(run) == 200
            and int(f["steps"]) == 8000
            and int(f["parameters"]) == 9104190,
            f,
        )
        for e, r in enumerate(run, 1):
            check(
                (int(r["epoch"]), int(r["steps"]), bool(r["val_dice"]))
                == (e, 40 * e, e % 5 == 0),
                r,
            )
        best = max(
            (r for r in run if r["val_dice"]), key=lambda r: float(r["val_dice"])
        )
        check(
            [best["epoch"], best["cut"], best["val_dice"]]
            == [f["epoch"], f["cut"], f["validation_dice"]],
            f,
        )
        if a in ALL[2:]:
            v = adapter[a, s]
            check(
                f["source"] == "new"
                and f["sha256"] == v["sha"]
                and v["cut"] == f["cut"]
                and float(v["max_prob_diff"]) == 0.0
                and v["replayed"] == f["validation_dice"],
                v,
            )
    check(not expected, "Missing seeds")


def verify(reports):
    verify_fits()
    computed = calculate()
    computed["id_blocks"] = sensitivity(computed["effects"])
    for name, values in computed.items():
        archived = rows(DATA / (name + ".csv"))
        for x, y in zip(values, archived, strict=True):
            for k, v in y.items():
                if k not in x:
                    check(not v, (name, k))
                elif isinstance(x[k], str):
                    check(x[k] == v, (name, k))
                else:
                    check(abs(float(x[k]) - float(v)) < 1e-9, (name, k, x[k], v))
        reports["paired_" + name] = [dict.fromkeys(archived[0], "") | r for r in values]
    for i, c in enumerate(ROADS):
        values = [
            r[k]
            for r in computed["effects"]
            if r["cohort"] == c
            for k in ("pp", "lower", "upper")
        ]
        compare(table(7)[3 + i][2:], values)
    means = {(r["cohort"], r["arm"]): r for r in computed["means"]}
    roads = {(r["cohort"], r["arm"]): r for r in rows("road_means.csv")}
    canada = {r["model"]: r for r in rows("canada.csv") if r["mode"] == "direct"}
    for i, a in enumerate(("snake", "linknet18") + ALL):
        line = [
            float(roads[c, a]["dice"]) if a in COMP else means[c, a]["Dice"]
            for c in ROADS
        ]
        for c in ("edm", "trans"):
            entry = canada[a] if c == "edm" and a in COMP else means[c, a]
            line.extend(float(entry[k]) for k in ("Dice", "Precision", "Recall"))
        compare(table(10)[i][1:], line)
    print(
        "Paired training: 12 new and 6 archived fits, 114 image-count sets, 15 contrasts, 18 block checks, Tables 7 and 10 verified."
    )
