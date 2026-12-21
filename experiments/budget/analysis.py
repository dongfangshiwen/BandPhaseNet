"""Reconstruct paired operating points from native-mask counts without a GPU."""

import argparse
import csv
import gzip
import io
from pathlib import Path

import numpy as np

from . import ARMS, BPS, COHORTS, SEEDS

DATA = Path(__file__).with_name("results")
MODES = ("transfer", "test_rank")
FIELDS = ("pixels", "gt", "tp", "fp", "segments", "recovered")
NAMES = ("fpr", "precision", "recall", "dice", "recovery")
METRICS = ("fixed", "dynamic", "difference")
DRAWS = 102400


def read(f):
    opener = gzip.open if f.suffix == ".gz" else open
    with opener(f, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def encoded(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode("utf8")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def extract(root):
    val = read(root / "validation.csv")
    lock = {(int(r["seed"]), r["arm"], int(r["bp"])): float(r["cut"]) for r in val}
    check(len(val) == len(lock) == 36, "Incomplete validation")
    for r in val:
        check(
            0 <= int(r["fp"]) <= int(r["background"]) * int(r["bp"]) // 10000,
            "Invalid validation budget",
        )
    banks = {}
    achieved = {}
    keys = set()
    for c, expected in zip(COHORTS, (236, 200, 118), strict=True):
        original = read(
            Path(__file__).resolve().parents[1] / "results" / "counts" / f"{c}.csv"
        )
        index = {
            r["id"]: (r["group"], int(r["pixels"]), int(r["gt"]), int(r["segments"]))
            for r in original
        }
        check(len(index) == expected, "Original sample count")
        groups = sorted({v[0] for v in index.values()})
        ix = {g: j for j, g in enumerate(groups)}
        banks[c] = np.zeros((len(ix), 2, 3, 3, 4, 6), dtype=np.int64)
        for s_ix, s in enumerate(SEEDS):
            src = root / f"counts_{s}.csv"
            raw = read(src if src.exists() else src.with_suffix(".csv.gz"))
            for r in raw:
                if r["cohort"] != c:
                    continue
                b = int(r["bp"])
                a = r["arm"]
                m = r["mode"]
                vals = [int(r[k]) for k in FIELDS]
                px, gt, tp, fp, seg, hits = vals
                check(
                    (r["group"], px, gt, seg) == index[r["id"]] and int(r["seed"]) == s,
                    "Pairing failed",
                )
                check(
                    0 <= hits <= seg and 0 <= tp <= gt and 0 <= fp <= px - gt,
                    "Invalid counts",
                )
                key = (c, s, a, m, b)
                pair = (*key, r["id"])
                check(pair not in keys, "Duplicate")
                keys.add(pair)
                t = float(r["cut"])
                check(
                    achieved.setdefault(key, t) == t and np.isfinite(t),
                    "Changing cutoff",
                )
                if m == "transfer":
                    check(t == lock[s, a, b], "Validation cutoff changed")
                banks[c][
                    ix[r["group"]], MODES.index(m), BPS.index(b), s_ix, ARMS.index(a)
                ] += vals
        check(
            len({k for k in keys if k[0] == c}) == expected * 72, "Missing comparisons"
        )
    return banks


def ratios(t):
    total, gt, tp, fp, n, ok = np.moveaxis(t.astype(float), -1, 0)
    return 100 * np.stack(
        [fp / (total - gt), tp / (tp + fp), tp / gt, 2 * tp / (tp + fp + gt), ok / n],
        axis=-1,
    )


def simultaneous(bank, seed):
    # One group draw per replicate for all arms and budgets. Reuse each
    # seed draw across all conditions. Validation thresholds stay fixed.
    groups = len(bank)
    rng = np.random.default_rng(seed)
    support = bank[:, 0, :, :, :, 4:]
    flat = support.reshape(groups, -1).astype(np.float64)
    draws = []
    for _ in range(DRAWS // 512):
        bag = rng.multinomial(groups, np.ones(groups) / groups, size=512)
        weights = rng.multinomial(3, np.ones(3) / 3, size=512)
        sums = (bag @ flat).reshape((512, *support.shape[1:]))
        score = 100 * sums[..., 1] / sums[..., 0]
        paired = (score[..., 1] - score[..., 0] + score[..., 3] - score[..., 2]) / 2
        draws.append((paired * weights[:, None, :]).sum(-1) / 3)
    return np.quantile(np.concatenate(draws), [0.025 / 9, 1 - 0.025 / 9], axis=0)


def summarize(root):
    banks = extract(root)
    values = []
    reports = []
    arms = []
    for i, c in enumerate(COHORTS):
        bank = banks[c]
        counts = bank.sum(0)
        check(
            np.all(
                counts[1, ..., 3] * 10000
                <= (counts[1, ..., 0] - counts[1, ..., 1])
                * np.array(BPS)[:, None, None]
            ),
            "Target rank exceeds cap",
        )
        r = ratios(counts)
        for idx in np.ndindex(r.shape[:-1]):
            m, b, s, a = idx
            arms.append(
                dict(
                    cohort=c,
                    mode=MODES[m],
                    bp=BPS[b],
                    seed=SEEDS[s],
                    arm=ARMS[a],
                    **{k: f"{v:.9f}" for k, v in zip(NAMES, r[idx], strict=True)},
                )
            )
        lo, hi = simultaneous(bank, 74000 + i)
        for m, mode in enumerate(MODES):
            for j, b in enumerate(BPS):
                point = r[m, j].reshape(3, 2, 2, len(NAMES))
                for setting, both in [
                    ("off", point[:, 0]),
                    ("on", point[:, 1]),
                    ("mean", point.mean(axis=1)),
                ]:
                    diff = both[:, 1] - both[:, 0]
                    f, d = both.mean(axis=0)
                    values.append(
                        dict(
                            cohort=c,
                            mode=mode,
                            bp=b,
                            centering=setting,
                            **{
                                f"{k}_{name}": f"{v:.9f}"
                                for k, scores in zip(
                                    METRICS, [f, d, d - f], strict=True
                                )
                                for name, v in zip(NAMES, scores, strict=True)
                            },
                            **{
                                f"s{s}_recovery": f"{x:.9f}"
                                for s, x in zip(SEEDS, diff[:, -1], strict=True)
                            },
                        )
                    )
                reports.append(
                    {
                        "cohort": c,
                        "mode": mode,
                        "bp": b,
                        "fixed_fpr": f"{f[0]:.6f}",
                        "dynamic_fpr": f"{d[0]:.6f}",
                        "fixed_precision": f"{f[1]:.6f}",
                        "dynamic_precision": f"{d[1]:.6f}",
                        "fixed_recovery": f"{f[-1]:.6f}",
                        "dynamic_recovery": f"{d[-1]:.6f}",
                        "delta_pp": f"{d[-1] - f[-1]:.6f}",
                        "low": f"{lo[j]:.6f}" if m == 0 else "",
                        "high": f"{hi[j]:.6f}" if m == 0 else "",
                        "groups": len(bank),
                        "segments": int(counts[m, j, 0, 0, 4]),
                    }
                )
    return {"summary": reports, "settings": values, "individual": arms}


def verify():
    result = summarize(DATA)
    checks = read(DATA / "checks.csv")
    check(
        len(checks) == 36
        and sum(int(r["n"]) for r in checks) == 6648
        and all(int(r["mismatch"]) == 0 for r in checks),
        "Archive cross-check",
    )
    fits = {
        (r["arm"], r["seed"]): r["sha256"]
        for r in read(DATA.parents[1] / "results/head_fits.csv")
    }
    check(
        all(
            fits[r["arm"], r["seed"]] == r["head_sha"]
            for r in read(DATA / "validation.csv")
        ),
        "Fit fingerprint",
    )
    with (DATA.parents[1] / "results/paper/table_09.csv").open(encoding="utf8") as f:
        paper = list(csv.reader(f))[10:]
    compare = [r for r in result["summary"] if r["mode"] == "transfer"]
    for ix, records in enumerate((compare, read(DATA / "sensitivity.csv"))):
        for i, b in enumerate(BPS):
            for j, c in enumerate(COHORTS):
                r = next(z for z in records if z["cohort"] == c and int(z["bp"]) == b)
                cell = (
                    "{:+.2f} [{:.2f}, {:.2f}]".format(
                        *[float(r[k]) for k in ("delta_pp", "low", "high")]
                    )
                ).replace("-", "−")
                check(cell == paper[ix * 3 + i][j + 1], "Budget table mismatch")
    for k, v in result.items():
        check(encoded(v) == (DATA / (k + ".csv")).read_bytes(), k + " differs")
    print(
        "Frozen heads: 36 validation cuts, 39,888 image records, 18 operating points and nine paired intervals verified."
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--from-run",
        type=Path,
        help="Regenerate CSV summaries in this inference directory",
    )
    args = p.parse_args()
    if args.from_run:
        for key, data in summarize(args.from_run).items():
            (args.from_run / (key + ".csv")).write_bytes(encoded(data))
    else:
        verify()
