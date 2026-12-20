"""Small offline checks for architecture, sampling, scoring and reconstruction."""

import hashlib
import json
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from bandphasenet.data import rows
from bandphasenet.model import BandPhaseNet, FusedOnly
from bandphasenet.runtime import PROTOCOL as WEIGHTS

from .design import ARCH, ARMS, PROTOCOL, RESULTS, SEEDS, SIZES
from .edmonton import SIZE, fuse, resize, restore, windows
from .evaluate import geometry, label_info, order_score, recovery
from .fit import batches
from .heads import Head, directions, losses


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_neutral_parent(self):
        net = BandPhaseNet()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 9104190)
        net.net.guide = FusedOnly()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 9102966)
        self.assertTrue(hasattr(net.net.core.native, "subpixels"))
        with torch.no_grad():
            z, _, fine = net.eval().forward_features(
                torch.zeros(1, 1, 256, 256, dtype=torch.uint8)
            )
        self.assertEqual(z.shape, (1, 1, 256, 256))
        self.assertEqual(fine.shape, (1, 16, 128, 128))

    def test_sampling(self):
        records = rows(RESULTS / "fits_check.csv")
        for seed in SEEDS:
            indices = batches(seed)
            self.assertEqual(indices.shape, (1200, 8))
            self.assertTrue((indices[:, :4] < 239).all())
            self.assertTrue((indices[:, 4:] >= 239).all())
            self.assertTrue((indices < 478).all())
            digests = {r["batches"] for r in records if int(r["seed"]) == seed}
            self.assertEqual(
                digests, {hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()}
            )

    def test_heads(self):
        a, p = torch.randn(2, 56, 6, 6), torch.randn(2, 4, 6, 6)
        for arm in ARMS:
            with self.subTest(arm=arm):
                m = Head(arm)
                self.assertEqual(m.size, SIZES.get(ARCH.get(arm, arm), 1207))
                self.assertTrue(torch.equal(m(a, p), p))
                with torch.no_grad():
                    m.out.weight.normal_()
                q = m(a, p)
                if arm == "shared":
                    torch.testing.assert_close(q - q.mean(1, True), p - p.mean(1, True))
                loss = losses(q, (p > 0).float())
                self.assertTrue(loss.isfinite().item())
                loss.backward()
                self.assertTrue(
                    all(torch.isfinite(v.grad).all() for v in m.parameters())
                )
                if arm == "no_dir":
                    torch.testing.assert_close(
                        q, m(torch.cat((a[:, :40], a[:, 40:] + 1), 1), p)
                    )

    def test_pixel_order_and_recovery(self):
        line = torch.zeros(1, 1, 12, 12)
        line[:, :, 6, :] = -1
        response = F.pixel_shuffle(directions(line), 2)
        self.assertTrue(torch.all(response[:, 0, 6, 2:-2] == 1))
        gt = np.zeros((256, 256), bool)
        gt[0, 0] = True
        pairs = label_info(gt)
        p = np.zeros((4, 128, 128))
        self.assertEqual(order_score(p, pairs), (3, 3))
        p[0, 0, 0] = 1
        self.assertEqual(order_score(p, pairs), (3, 6))
        gt[16, 10:16] = True
        shape = geometry(gt)
        self.assertEqual(recovery(gt, shape), (1, 1))
        gt[16, 12:16] = False
        self.assertEqual(recovery(gt, shape), (1, 0))

    def test_scales_and_cutoffs(self):
        raw = np.random.default_rng(17).integers(0, 256, SIZE, dtype=np.uint8)
        self.assertTrue(np.array_equal(raw, fuse(windows(raw))))
        self.assertEqual(resize(raw, "aspect").shape, (256, 256))
        marker = np.ones((256, 256), np.float32)
        marker[56:200] = 0
        self.assertEqual(float(restore(marker, "aspect").max()), 0.0)
        scale = json.loads((PROTOCOL / "scale.json").read_text())
        records = json.loads((WEIGHTS / "checkpoints.json").read_text())
        for r in records:
            if r["stage"] == "road":
                self.assertEqual(
                    scale["weights"][f"own_{r['seed']}"], [r["cut"], r["sha256"]]
                )


if __name__ == "__main__":
    unittest.main()
