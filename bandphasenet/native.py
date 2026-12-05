"""Residual encoder, directional CNN stream and the first native-logit prediction."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from .features import LocalContrast, block, normalized, structural_inputs, up


def resize(x, reference):
    return F.interpolate(
        x, size=reference.shape[-2:], mode="bilinear", align_corners=False
    )


def conv(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )


class Residual(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.main = nn.Sequential(
            conv(c_in, c_out, stride),
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.skip = (
            nn.Identity()
            if c_in == c_out and stride == 1
            else nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out)
            )
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.main(x) + self.skip(x))


class ResNetContext(nn.Module):
    channels = (64, 64, 128, 256, 512)

    def __init__(self):
        super().__init__()
        net = resnet18(weights=None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.stages = nn.ModuleList(
            [nn.Sequential(net.maxpool, net.layer1), net.layer2, net.layer3]
        )

    def forward(self, x):
        x = self.stem(
            x.expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        )
        out = [x]
        for stage in self.stages:
            x = stage(x)
            out.append(x)
        return out


class Fuse(nn.Module):
    def __init__(self, deep, skip, width):
        super().__init__()
        self.deep = nn.Conv2d(deep, width, 1, bias=False)
        self.skip = nn.Conv2d(skip, width, 1, bias=False)
        self.mix = nn.Sequential(conv(2 * width, width), Residual(width, width))

    def forward(self, x, skip):
        return self.mix(torch.cat([resize(self.deep(x), skip), self.skip(skip)], 1))


class Readout(nn.Sequential):
    def __init__(self, channels):
        super().__init__(
            nn.Conv2d(channels, 12, 3, padding=1), nn.SiLU(), nn.Conv2d(12, 3, 1)
        )

    def forward(self, x):
        if x.shape[-1] > 256:
            x = F.avg_pool2d(x, 2)
        return super().forward(x)


class DirectionalDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = ResNetContext()
        self.detail = nn.Sequential(conv(9, 16), Residual(16, 16))
        self.u16 = Fuse(512, 256, 80)
        self.u8 = Fuse(80, 128, 48)
        self.u4 = Fuse(48, 64, 32)
        self.u2 = Fuse(32, 64, 24)
        self.sem = nn.Conv2d(24, 1, 1)
        self.detail_mix = nn.Sequential(conv(40, 24), conv(24, 16))
        self.local = nn.Conv2d(16, 1, 1)
        self.edges = nn.ModuleList(nn.Conv2d(k, 1, 1) for k in (16, 32, 48))
        self.gate = nn.Sequential(nn.Conv2d(8, 12, 1), nn.SiLU(), nn.Conv2d(12, 1, 1))


class NativeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Sequential(block(64, 32), nn.Conv2d(32, 2, 1))
        self.strength = nn.Parameter(torch.tensor(-0.6))
        self.norm = LocalContrast()
        self.cnn = DirectionalDecoder()
        self.projection = nn.Sequential(
            nn.Conv2d(256, 512, 1, 2, bias=False), nn.BatchNorm2d(512)
        )
        self.geometry = Readout(16)
        self.geo_mix = nn.Conv2d(3, 1, 1, bias=False)
        self.subpixels = nn.Sequential(
            nn.Conv2d(22, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 4, 1)
        )
        self.add16 = nn.Conv2d(64, 256, 1)
        self.add32 = nn.Conv2d(64, 512, 1)

    def forward(self, raw, features):
        occupancy, joint = self.readout(features).float().chunk(2, dim=1)
        prior = occupancy - F.softplus(self.strength) * joint.sigmoid()
        high = raw.float()
        low = F.interpolate(
            high, scale_factor=0.5, mode="bilinear", align_corners=False, antialias=True
        )
        lo, hi = self.norm(*normalized(low, high), False)
        b = self.cnn
        f2, f4, f8, f16 = b.context(lo)
        deep = self.projection(f16)
        f16 = f16 + self.add16(up(features, f16.shape[-2:]))
        f32 = F.relu(deep + self.add32(up(features, deep.shape[-2:])))
        mid = b.u8(b.u16(f32, f16), f8)
        quarter = b.u4(mid, f4)
        half = b.u2(quarter, f2)
        structure = structural_inputs(lo, False)
        fine = b.detail_mix(
            torch.cat((up(half, lo.shape[-2:]), b.detail(structure)), 1)
        )
        semantic = up(b.sem(half), lo.shape[-2:]).float()
        detail = b.local(fine).float()
        p, q = semantic.sigmoid(), detail.sigmoid()
        delta = (p - q).abs()
        edge = torch.cat(
            (
                p,
                q,
                delta,
                b.edges[0](fine).float().sigmoid(),
                up(b.edges[1](quarter).float(), lo.shape[-2:]).sigmoid(),
                up(b.edges[2](mid).float(), lo.shape[-2:]).sigmoid(),
                structure[:, 3::2].amax(1, keepdim=True).tanh(),
                structure[:, 4::2].amax(1, keepdim=True).tanh(),
            ),
            1,
        )
        gate = (
            b.gate(edge).float() + self.geo_mix(self.geometry(fine).tanh()).float()
        ).sigmoid()
        coarse = torch.lerp(semantic, detail, gate) + up(prior, lo.shape[-2:])
        residual = hi - F.avg_pool2d(F.pad(hi, (1,) * 4, mode="replicate"), 3, 1)
        phases = self.subpixels(
            torch.cat([coarse, fine, delta, F.pixel_unshuffle(residual, 2)], 1)
        ).float()
        z = up(coarse, hi.shape[-2:]) + F.pixel_shuffle(
            phases - phases.mean(1, keepdim=True), 2
        )
        return z, occupancy, joint, fine
