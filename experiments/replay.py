"""Verify manuscript values using native counts, with no images or GPU required."""

import argparse
import csv
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

from .design import ARMS, MODELS, MODES, PROTOCOL, RESULTS, ROADS, ROOT, SEEDS

METRICS = ("Dice", "Order", "Recovery")
EFFECTS = ("dynamic_minus_conv", "centered_on_minus_off", "interaction")
CONTRAST = np.array([[-0.5, -0.5, 0.5, 0.5], [-0.5, 0.5, -0.5, 0.5], [1, -1, -1, 1]])


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(number):
    with (RESULTS / "paper" / f"table_{number:02}.csv").open(encoding="utf-8") as f:
        return list(csv.reader(f))[1:]


def compare(cells, values):
    """Respect the decimal precision printed in each manuscript cell."""
    printed = re.findall(r"[-+]?\d+\.\d+", " ".join(cells).replace("−", "-"))
    check(len(printed) == len(values), f"Different number of values in {cells}")
    for s, v in zip(printed, values):
        places = len(s.split(".")[1])
        check(float(s) == float(f"{v:.{places}f}"), f"{s} differs from {v} in {cells}")


def indexed(file, keys):
    data = rows(file)
    index = {tuple(r[k] for k in keys): r for r in data}
    check(len(data) == len(index), f"Repeated keys in {file}")
    return index


def check_seeds():
    methods = [
        "snake",
        "dmsr_author",
        "hr64",
        "linknet18",
        "deeplab_mobile",
        "segformer_b0",
        "own",
    ]
    scores = indexed("road_means.csv", ("cohort", "arm"))
    for file, arms, cols, n in (
        (
            "road_seeds.csv",
            methods,
            ["dice", "iou", "precision", "recall", "skeleton_recall"],
            3,
        ),
        (
            "gate_seeds.csv",
            ["own", "tied_gate", "plain_conv", "both"],
            ["Dice", "recovery", "recall_at1"],
            5,
        ),
        (
            "replacement_seeds.csv",
            ["own", "plain_conv", "shared", "reassembly", "sampling"],
            ["Dice"],
            3,
        ),
    ):
        data = indexed(file, ("arm", "cohort", "seed"))
        for i, a in enumerate(arms):
            mean = np.mean(
                [
                    [[float(data[a, c, str(s)][k]) for k in cols] for c in ROADS]
                    for s in (17, 29, 47, 71, 89)[:n]
                ],
                axis=0,
            )
            if file == "road_seeds.csv":
                params = int(scores["deep", a]["parameters"]) / 1e6
                compare(table(2)[i][1:], [params, *mean[:, :2].ravel()])
                compare(table(3)[i][1:], mean[1:, 2:].ravel())
                for c, v in zip(ROADS, mean):
                    np.testing.assert_allclose(
                        v, [float(scores[c, a][k]) for k in cols], atol=1e-10
                    )
            elif file == "gate_seeds.csv":
                compare(table(5)[i + 1][1:], mean[:, 0])
                compare(table(5)[i + 10][1:], mean[:, 1:].ravel())
            else:
                compare(table(6)[i][2:], mean.ravel())
    print("Tables 2, 3, 5 and 6: seed means verified.")


def head_bank(cohort, retained):
    data = defaultdict(list)
    for r in rows(f"counts/{cohort}.csv"):
        data[r["arm"], int(r["seed"])].append(r)
    ref = data[ARMS[0], SEEDS[0]]
    expected = {"deep": 236, "crack500": 200, "cfd": 118, "edm": 593}[cohort]
    check(
        len(data) == 24 and len({r["id"] for r in ref}) == len(ref) == expected, cohort
    )
    if cohort == "edm":
        check([(r["id"], r["gt"]) for r in ref] == retained, "Edmonton mask mismatch")
    fields = ["id", "group", "gt", "pixels"]
    columns = ["gt", "pred", "tp"]
    if cohort != "edm":
        fields += ["pairs", "segments"]
        columns += ["pairs", "correct2", "segments", "recovered"]
    groups, ids = np.unique([r["group"] for r in ref], return_inverse=True)
    bank = np.zeros((len(groups), len(ARMS), 3, len(columns)))
    for a, arm in enumerate(ARMS):
        for s, seed in enumerate(SEEDS):
            run = data[arm, seed]
            check(
                all(
                    r[k] == t[k] for r, t in zip(ref, run, strict=True) for k in fields
                ),
                (arm, seed),
            )
            values = np.array([[int(r[k]) for k in columns] for r in run])
            check(
                (values >= 0).all() and (values[:, 2] <= values[:, :2].min(1)).all(),
                "Bad counts",
            )
            np.add.at(bank[:, a, s], ids, values)
    return bank


def metrics(bank):
    x = np.moveaxis(bank, -1, 0)
    v = [200 * x[2] / (x[0] + x[1])]
    if len(x) == 7:
        v.extend([50 * x[4] / x[3], 100 * x[6] / x[5]])
    return np.stack(v, axis=-1)


def bootstrap(bank, ci, factorial):
    """Keep the same group and seed draws across paired arms and outcomes."""
    n = len(bank)
    family = 27 if factorial else 6
    rng = np.random.default_rng((702357 if factorial else 690210) + ci)
    subset = bank[:, :4] if factorial else bank[:, [7, 6]]

    def diff(x):
        v = metrics(x)
        if factorial:
            return np.einsum("ka,...asm->...ksm", CONTRAST, v)
        return (v[..., 0, :, :2] - v[..., 1, :, :2])[..., None, :, :]

    point = diff(subset.sum(0)).mean(axis=1)
    draws = []
    for _ in range(200):
        bags = rng.multinomial(n, np.ones(n) / n, size=512)
        weights = rng.multinomial(3, np.ones(3) / 3, size=512)
        counts = (bags @ subset.reshape(n, -1)).reshape((512, *subset.shape[1:]))
        draws.append((diff(counts) * weights[:, None, :, None]).sum(axis=2) / 3)
    bounds = np.quantile(
        np.concatenate(draws), [0.025 / family, 1 - 0.025 / family], axis=0
    )
    return np.stack([point, *bounds], axis=-1)


def selections(runs):
    curves = defaultdict(list)
    for record in rows("training_curves.csv"):
        curves[record["arm"], record["seed"]].append(record)
    check(len(curves) == len(runs) == 24, "Expected 24 fits")
    for key, run in runs.items():
        trace = curves[key]
        check([int(r["step"]) for r in trace] == list(range(100, 1201, 100)), key)
        val = [r for r in trace if r["validation"]]
        check([int(r["step"]) for r in val] == [300, 600, 900, 1200], key)
        best = max(val, key=lambda r: float(r["validation"]))
        check(
            all(best[k] == run[k] for k in ("step", "loss", "validation", "cut")), key
        )
    matched = rows("fits_check.csv")
    check(len(matched) == 12, "Incomplete crossed design")
    for r in matched:
        fit = runs[r["arm"], r["seed"]]
        check(
            (r["cut"], r["selection"], r["weight"])
            == (fit["cut"], fit["step"], fit["sha256"]),
            r["arm"],
        )
    replay = rows("replay.csv")
    check(
        sum(int(r["n"]) for r in replay) == 6882
        and all(int(r["different"]) == 0 for r in replay),
        "Archived control replay differs",
    )


def heads(retained, reports):
    means = []
    runs = indexed("head_fits.csv", ("arm", "seed"))
    selections(runs)
    original = indexed("raw.csv", ("cohort", "arm", "seed"))
    means40 = indexed("points.csv", ("cohort", "arm"))
    order = indexed("order_effects.csv", ("cohort", "endpoint"))
    effects = indexed("effects.csv", ("cohort", "effect", "metric"))
    for ci, c in enumerate((*ROADS, "edm")):
        bank = head_bank(c, retained)
        v = metrics(bank.sum(0))
        means.append(v.mean(axis=1)[:, :2])
        for i, arm in enumerate(ARMS[:4]):
            names = METRICS[: v.shape[-1]]
            expected = [
                [float(original[c, arm, str(seed)][k]) for k in names] for seed in SEEDS
            ]
            np.testing.assert_allclose(v[i], expected, rtol=0, atol=1e-10)
            np.testing.assert_allclose(
                v[i].mean(axis=0),
                [float(means40[c, arm][k]) for k in names],
                rtol=0,
                atol=1e-10,
            )
        for a, arm in enumerate(ARMS):
            for s, seed in enumerate(SEEDS):
                reports["heads"].append(
                    dict(cohort=c, arm=arm, seed=seed, **dict(zip(METRICS, v[a, s])))
                )
        if c == "edm":
            continue
        for factorial in (False, True):
            estimates = bootstrap(bank, ci, factorial)
            for (i, j), point in np.ndenumerate(estimates[:, :, 0]):
                metric = METRICS[j]
                effect = EFFECTS[i] if factorial else "phase_minus_shared"
                vals = estimates[i, j]
                if factorial:
                    row = effects[c, effect, metric]
                    check(int(row["groups"]) == len(bank), c)
                    fields = ("pp", "low", "high")
                    cells = [table(9)[3 * i + j][ci + 1]]
                else:
                    row = order[c, metric.lower()]
                    fields = ("delta", "lo", "hi")
                    cells = [table(7)[ci][2 + j]]
                np.testing.assert_allclose(
                    vals, [float(row[f]) for f in fields], rtol=0, atol=1e-10
                )
                compare(cells, vals)
                reports["contrasts"].append(
                    {
                        "cohort": c,
                        "effect": effect,
                        "metric": metric,
                        "pp": point,
                        "low": vals[1],
                        "high": vals[2],
                    }
                )
    for i, arm in enumerate(ARMS):
        row = table(8)[i]
        compare(row[2:], np.concatenate(means, axis=1)[i])
        for s in SEEDS:
            fit = runs[arm, str(s)]
            check(
                int(fit["params"]) == int(row[1].replace(",", ""))
                and int(fit["updates"]) == 1200,
                arm,
            )
    print(
        "Tables 7–9: eight variants, 24 fits, 33 paired estimates and intervals verified."
    )


def scale(retained, reports):
    data = defaultdict(list)
    for r in rows("counts/scale.csv"):
        data[r["model"], r["mode"], r["seed"]].append(r)
    seeds = indexed("canada_seeds.csv", ("model", "mode", "seed"))
    summary = indexed("canada.csv", ("model", "mode"))
    manifest = json.loads((PROTOCOL / "scale.json").read_text())
    fields = ["Dice", "Precision", "Recall", "Prediction_over_GT", "FPR", "No_overlap"]
    check(len(data) == len(seeds) == 27, "Missing scale run")
    for i, model in enumerate(MODELS):
        values = []
        for mode in MODES:
            scores = []
            for seed in SEEDS:
                key = model, mode, str(seed)
                run = data[key]
                check(
                    int(seeds[key]["cut"]) == manifest["weights"][f"{model}_{seed}"][0],
                    key,
                )
                check([(r["id"], r["gt"]) for r in run] == retained, key)
                x = np.array(
                    [[int(r[k]) for k in ("gt", "pred", "tp", "pixels")] for r in run]
                )
                check(
                    (x[:, 0] > 0).all()
                    and (x[:, 2] <= x[:, :2].min(1)).all()
                    and (x[:, 3] == 1920 * 1080).all(),
                    key,
                )
                g, p, t, n = map(int, x.sum(0))
                vals = [
                    200 * t / (g + p),
                    100 * t / max(1, p),
                    100 * t / g,
                    p / g,
                    100 * (p - t) / (n - g),
                    int((x[:, 2] == 0).sum()),
                ]
                np.testing.assert_allclose(
                    vals, [float(seeds[key][k]) for k in fields], rtol=0, atol=1e-10
                )
                scores.append(vals)
                reports["scale"].append(
                    dict(model=model, mode=mode, seed=seed, **dict(zip(fields, vals)))
                )
            avg = np.mean(scores, axis=0)
            np.testing.assert_allclose(
                avg, [float(summary[model, mode][k]) for k in fields], atol=1e-10
            )
            values.extend(avg[:3])
        with (RESULTS / "edmonton_modes.csv").open(encoding="utf8") as f:
            compare(list(csv.reader(f))[i + 1][1:], values)
    print(
        "Edmonton scale diagnostic: 27 runs on the same 593 positive frames verified."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="Optional new directory for regenerated CSV files"
    )
    args = parser.parse_args()
    files = json.loads((ROOT / "checksums.json").read_text())
    for name, digest in files.items():
        check(
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest,
            f"Checksum failure: {name}",
        )
    retained = [
        (r["id"], r["gt"]) for r in rows(PROTOCOL / "edmonton.csv") if int(r["keep"])
    ]
    check(len(retained) == len(set(retained)) == 593, "Invalid Edmonton split")
    reports = defaultdict(list)
    check_seeds()
    heads(retained, reports)
    scale(retained, reports)
    from .paired.replay import verify

    verify(reports)
    from .budget.analysis import verify as verify_budget

    for k, v in verify_budget().items():
        reports["budget_" + k] = v
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, data in reports.items():
            with (args.out / f"{name}.csv").open("w", newline="", encoding="utf8") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(data)


if __name__ == "__main__":
    main()
