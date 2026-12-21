"""Post hoc sensitivity check. Refit the diagnostic FPR cut inside every draw."""

import argparse
from pathlib import Path

import numpy as np

from .analysis import ARMS, BPS, COHORTS, DATA, DRAWS, SEEDS, check, encoded, read


def hit_counts(negative, positive, bg, bags):
    """Each column is a distinct critical segment score, highest first.

    The kth segment is recoverable iff at most floor(alpha*B) background
    scores are at least as high as its critical score. Repeated draw weights
    implement pooled recalibration, including when scores are tied.
    """
    n = negative.shape[1]
    bg_total = bags @ bg
    limit = np.floor(bg_total[:, None] * np.array(BPS) / 10000)
    # All matrix entries represent exact integer counts under float64.
    grid = bags @ negative
    ends = np.column_stack([(grid <= p[:, None]).sum(1) for p in limit.T])
    numer = np.zeros(ends.shape)
    for j in range(3):
        numer[:, j] = np.einsum("ij,ij->i", bags, positive[ends[:, j]])
    check(np.all(ends <= n), "Rank index error")
    return 100 * numer / (bags @ positive[-1])[:, None]


def sensitivity(root):
    reference = {
        (r["cohort"], int(r["bp"])): r
        for r in read(root / "summary.csv")
        if r["mode"] == "test_rank"
    }
    checks = {
        (r["cohort"], int(r["bp"]), r["arm"], int(r["seed"])): float(r["recovery"])
        for r in read(root / "individual.csv")
        if r["mode"] == "test_rank"
    }
    result = []
    for i, c in enumerate(COHORTS):
        n = int(reference[c, 25]["groups"])
        rng = np.random.default_rng(74000 + i)
        # Same random draws as the transfer analysis.
        samples = [
            (
                rng.multinomial(n, np.ones(n) / n, size=512),
                rng.multinomial(3, np.ones(3) / 3, size=512),
            )
            for _ in range(DRAWS // 512)
        ]
        bags = np.vstack([a for a, _ in samples]).astype(float)
        weights = np.vstack([b for _, b in samples]).astype(float)
        effects = np.zeros((DRAWS, 3))
        for s_idx, s in enumerate(SEEDS):
            for arm, sign in zip(ARMS, (-1, 1, -1, 1), strict=True):
                with np.load(
                    root / "ranks" / f"{c}_{s}_{arm}.npz", allow_pickle=False
                ) as z:
                    neg = np.cumsum(z["below"], axis=1, dtype=float)
                    pos = np.pad(
                        np.cumsum(z["segments"], axis=1, dtype=float), ((0, 0), (1, 0))
                    ).T.copy()
                    bg = z["background"].astype(float)
                pred = hit_counts(neg, pos, bg, np.ones((1, n)))[0]
                np.testing.assert_allclose(
                    pred, [checks[c, b, arm, s] for b in BPS], atol=1e-8, rtol=0
                )
                for j in range(0, DRAWS, 1024):
                    ix = slice(j, j + 1024)
                    effects[ix] += (
                        sign
                        / 6
                        * weights[ix, s_idx, None]
                        * hit_counts(neg, pos, bg, bags[ix])
                    )
        low, high = np.quantile(effects, [0.025 / 9, 1 - 0.025 / 9], axis=0)
        for b, l, h in zip(BPS, low, high, strict=True):
            result.append(
                {
                    "cohort": c,
                    "bp": b,
                    "delta_pp": reference[c, b]["delta_pp"],
                    "low": f"{l:.6f}",
                    "high": f"{h:.6f}",
                    "draws": DRAWS,
                }
            )
            print(result[-1], flush=True)
    return encoded(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path)
    args = parser.parse_args()
    if args.from_run:
        (args.from_run / "sensitivity.csv").write_bytes(sensitivity(args.from_run))
    else:
        check(
            sensitivity(DATA) == (DATA / "sensitivity.csv").read_bytes(),
            "Recalibration check failed",
        )
        print("Matched-rank sensitivity verified.")
