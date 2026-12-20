"""Public model interfaces. Both models consume grayscale intensities in [0, 255]."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import ViTModel
from .refinement import BandFusion, PhaseDecoder
from .features import up


class FusedOnly(nn.Module):
    """Pass through the fused logits when training the neutral parent."""

    def forward(self, raw, fused, fine):
        return fused


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = BandFusion()
        self.guide = PhaseDecoder()

    def forward(self, raw, wide):
        fused, tokens, fine = self.core(raw, wide)
        return self.guide(raw, fused, fine), tokens, fine


class BandPhaseNet(nn.Module):
    """Return one 256 x 256 foreground logit map for each grayscale image."""

    def __init__(self, seed=17):
        super().__init__()
        self.net = Decoder()
        with torch.random.fork_rng(devices=[]):
            self.prepare_training(seed)

    def prepare_training(self, seed):
        """Reinitialize on the training device using the road-stage RNG order."""
        device = next(self.parameters()).device
        self.net.to(memory_format=torch.channels_last)
        torch.manual_seed(seed)
        self.net.core.encoder.vit = ViTModel(
            self.net.core.encoder.vit.config, add_pooling_layer=False
        ).to(device)
        reserved = {id(p) for p in self.net.core.encoder.vit.parameters()}
        for module in self.modules():
            direct = list(module.parameters(recurse=False))
            if (
                direct
                and all(id(p) not in reserved for p in direct)
                and isinstance(
                    module,
                    (nn.Conv2d, nn.Linear, nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d),
                )
            ):
                module.reset_parameters()
        with torch.no_grad():
            self.net.core.native.strength.fill_(-0.6)
            self.net.core.token_strength.fill_(-0.6)
            for layer in (self.net.core.gate[-1], self.net.guide.out):
                layer.weight.zero_()
                layer.bias.zero_()

    def forward_features(self, raw):
        if raw.ndim != 4 or raw.shape[1:] != (1, 256, 256):
            raise ValueError(
                "Expected N x 1 x 256 x 256 grayscale intensities in [0, 255]."
            )
        wide = F.avg_pool2d(F.pad(raw.float(), (128,) * 4, mode="reflect"), 2)
        logits, tokens, fine = self.net(raw, wide)
        return up(logits.float(), raw.shape[-2:]), tokens, fine

    def forward(self, raw):
        return self.forward_features(raw)[0]


class SpatialBandPhaseNet(nn.Module):
    """Industrial adaptation with six prototypes and a bounded logit correction."""

    def __init__(self, base=None, seed=17, spatial=True):
        super().__init__()
        self.base = base if base is not None else BandPhaseNet(seed)
        self.spatial = spatial
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(51000 + seed)
            self.project = nn.Sequential(
                nn.Conv2d(80, 16, 1, bias=False), nn.GroupNorm(4, 16), nn.SiLU()
            )
            self.centers = nn.Parameter(torch.randn(6, 16) * 0.25)
        self.bias = nn.Parameter(torch.zeros(()))
        with torch.no_grad():
            self.centers[3:].copy_(self.centers[:3])

    def forward(self, raw, aux=False):
        local, semantic, fine = self.base.forward_features(raw)
        fine = F.avg_pool2d(fine, 2)
        semantic = up(semantic, fine.shape[-2:])
        projected = F.normalize(
            self.project(torch.cat((semantic, fine), 1)).float(), dim=1
        )
        kernels = F.normalize(self.centers.float(), dim=1)[:, :, None, None]
        crack, background = (6 * F.conv2d(projected, kernels).float()).chunk(2, dim=1)
        support = (
            crack.logsumexp(1, keepdim=True)
            - background.logsumexp(1, keepdim=True)
            + self.bias
        )
        shift = 2 * torch.tanh(support * 0.5)
        correction = (
            up(shift, local.shape[-2:])
            if self.spatial
            else shift.mean((2, 3), keepdim=True)
        )
        logits = local + correction
        return (logits, support) if aux else logits
