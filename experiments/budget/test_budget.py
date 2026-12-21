"""Synthetic checks for finite-sample thresholds and rank-based recalibration."""

import unittest

import numpy as np

from . import BPS
from .infer import cuts
from .ranks import sufficient
from .sensitivity import hit_counts


class TestBudget(unittest.TestCase):
    def test_strict(self):
        x = np.arange(10000, dtype=float)
        x[-120:] = x[-120]
        y = np.zeros_like(x, dtype=bool)
        for t in cuts([x], [y]):
            self.assertEqual(int((x > t).sum()), 0)

    def test_refit(self):
        # Compare direct threshold selection with counts across ties, multiple
        # fields in one group, odd/even segment lengths and repeated groups.
        rng = np.random.default_rng(7417)
        labels = np.zeros((100, 100), dtype=np.int32)
        for i, n in enumerate([5, 6, 11, 12, 13, 14], 1):
            labels[i, :n] = i
        geo = (labels, np.bincount(labels.ravel()), np.arange(1, 7))
        gs = [labels > 0] * 4
        ids = [0, 0, 1, 2]
        rr = [{"group": str(i)} for i in ids]
        scores = [rng.integers(0, 500, size=labels.shape).astype(float) for _ in ids]
        for p, g in zip(scores, gs, strict=True):
            p[g] = rng.integers(493, 500, size=int(g.sum()))
        z = sufficient(rr, [geo] * 4, gs, scores)
        bags = np.array([[1, 1, 1], [0, 2, 1], [1, 0, 2], [3, 0, 0]], float)
        actual = hit_counts(
            z["below"].cumsum(1),
            np.pad(z["segments"].cumsum(1), ((0, 0), (1, 0))).T,
            z["background"],
            bags,
        )
        for bag, res in zip(bags, actual, strict=True):
            fields = [scores[k] for k, j in enumerate(ids) for _ in range(int(bag[j]))]
            for b, t, r in zip(
                BPS, cuts(fields, [gs[0]] * len(fields)), res, strict=True
            ):
                hits = sum(
                    2 * np.sum(x[labels == i] > t) >= np.sum(labels == i)
                    for x in fields
                    for i in geo[2]
                )
                self.assertAlmostEqual(100 * hits / (len(fields) * 6), r)
                self.assertLessEqual(
                    10000 * sum((x[labels == 0] > t).sum() for x in fields),
                    b * len(fields) * int((labels == 0).sum()),
                )


if __name__ == "__main__":
    unittest.main()
