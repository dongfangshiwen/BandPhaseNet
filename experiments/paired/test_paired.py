"""Small CPU checks of the training paths and the recorded evaluation split."""

import unittest
import numpy as np
import torch
from torch.nn import functional as F
from bandphasenet.data import rows
from bandphasenet.refinement import PhaseDecoder
from ..design import PROTOCOL
from .train import mixed, consistency, zoom, objective
from .evaluate import counts
from .replay import verify_fits


class PairedTests(unittest.TestCase):
    def test_shared_predictions(self):
        torch.manual_seed(17)
        n = PhaseDecoder()
        self.assertEqual(sum(p.numel() for p in n.parameters()), 1224)
        with torch.no_grad():
            n.out.weight.normal_(std=0.1)
            raw = torch.randint(0, 256, (2, 1, 32, 32)).float()
            z = torch.randn_like(raw)
            fine = torch.randn(2, 16, 16, 16)
            specific = n(raw, z, fine)
            n.shared = True
            shared = n(raw, z, fine)
            expected = F.interpolate(
                F.avg_pool2d(specific - z, 2), scale_factor=2, mode="nearest"
            )
            torch.testing.assert_close(shared, z + expected)
            self.assertFalse(torch.allclose(specific, shared))

    def test_mixed_cell(self):
        offset = torch.tensor(0.0, requires_grad=True)
        y = torch.tensor([[[[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]])
        z = torch.zeros_like(y) + offset
        # Only the first cell counts. Its fractional label is 1/4.
        mixed(z, y).backward()
        self.assertAlmostEqual(float(offset.grad), 0.25)
        self.assertEqual(float(mixed(z.detach(), 0 * y)), 0.0)

    def test_half_view(self):
        image = torch.arange(256 * 256).view(1, 1, 256, 256).float()
        reduced = zoom(image)
        torch.testing.assert_close(
            reduced[:, :, 64:192, 64:192], F.avg_pool2d(image, 2).round()
        )
        full = torch.ones_like(image, requires_grad=True)
        small = torch.zeros_like(image, requires_grad=True)
        consistency(full, small, torch.zeros_like(image)).backward()
        self.assertIsNone(full.grad)
        self.assertGreater(small.grad.abs().sum().item(), 0.0)
        self.assertEqual(small.grad[:, :, :64].abs().sum().item(), 0.0)

    def test_matched_batches(self):
        # The reduced views must enter the same forward pass even at zero loss.
        for size in (5, 6):
            x = torch.arange(size * 256**2).reshape(size, 1, 256, 256).float() % 251
            y = (x > 210).float()
            k = size // 3
            observed = []

            def forward(t):
                observed.append(t.clone())
                return t / 128 - 1

            for active, control in (("scale", "view"), ("joint", "mixedview")):
                with_loss = objective(active, forward, x, y)
                no_loss = objective(control, forward, x, y)
                torch.testing.assert_close(observed[-2], observed[-1])
                torch.testing.assert_close(observed[-1], torch.cat([x, zoom(x[:k])]))
                z = observed[-1] / 128 - 1
                delta = 0.25 * consistency(z[:k], z[size:], y[:k])
                self.assertGreater(float(delta), 0)
                torch.testing.assert_close(with_loss - no_loss, delta)

    def test_cutoff(self):
        r = counts(
            {"id": "x", "group": "x"},
            np.array([[True, False]]),
            np.array([[64, 63]], np.float32) / 255,
            64,
        )
        self.assertEqual((r["tp"], r["pred"]), (1, 1))

    def test_split_and_logs(self):
        fields = rows(PROTOCOL / "cracktrans.csv")
        keep = [r for r in fields if int(r["keep"])]
        self.assertEqual((len(fields), len(keep)), (455, 312))
        self.assertTrue(all(int(r["gt"]) > 0 for r in keep))
        for r in fields:
            self.assertEqual(
                bool(int(r["keep"])),
                not int(r["exact"])
                and max(float(r["past"]), float(r["within"])) < 0.985,
            )
        verify_fits()
