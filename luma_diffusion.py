"""Denoise RGB means of the same pixels grouped by raw luminance."""
import torch
from torch.nn import functional as F

from palette import describe
from region_diffusion import RegionDiffusion, RegionHead
from scale_clip import AdaptiveAnchor
from scene_clip import regions


def gray(x):
    return .299*x[:, 0]+.587*x[:, 1]+.114*x[:, 2]


def groups(x):
    # Both supported resolutions have an integral number of pixels per bin.
    order = gray(x).flatten(1).argsort(1)
    def aggregate(values):
        sorted_values = values.flatten(2).gather(2, order[:, None].expand(-1, values.size(1), -1))
        return sorted_values.unflatten(2, (64, -1)).mean(3).transpose(1, 2)
    return aggregate


def aligned_pairs(x, y):
    aggregate = groups(x)
    return regions(x, aggregate), aggregate(y)


class LumaHead(RegionHead):
    def neighbours(self, rgb):
        return F.avg_pool1d(rgb.transpose(1, 2), 5, 1, 2, count_include_pad=False).transpose(1, 2)


def interpolate(x, source, shifts):
    # Interpolate by observed brightness. Tied pixels receive the same edit.
    knots = gray(source.transpose(1, 2))
    uniform = torch.linspace(0, 1, 64, device=x.device, dtype=x.dtype)
    knots = .98*knots+.02*uniform
    axis = torch.linspace(0, 1, 256, device=x.device, dtype=x.dtype)
    k = torch.searchsorted(knots, axis.expand(len(x), -1).contiguous()).clamp(1, 63)
    low = knots.gather(1, k-1)
    weight = ((axis-low)/(knots.gather(1, k)-low)).clamp(0, 1)
    idx = k[:, :, None].expand(-1, -1, 3)
    lut = torch.lerp(shifts.gather(1, idx-1), shifts.gather(1, idx), weight[:, :, None])
    lut = lut.transpose(1, 2)
    # Bound the slope to limit the amplification of local brightness noise.
    lut = F.pad(lut.diff(dim=2).clamp(-.55/255, .55/255).cumsum(2), (1, 0))
    pos = gray(x).flatten(1)[:, None]*255
    i = pos.long().clamp(0, 254).expand(-1, 3, -1)
    delta = torch.lerp(lut.gather(2, i), lut.gather(2, i+1), pos-i)
    delta = delta.reshape_as(x)
    return delta-delta.mean((2, 3), keepdim=True)


class LumaDiffusion(RegionDiffusion):
    def __init__(self):
        super().__init__()
        self.scene_head = LumaHead()

    def parts(self, x):
        base = AdaptiveAnchor.forward(self, x).clamp(0, 1)
        aggregate = groups(x)
        patches = regions(x, aggregate)
        dc, curve, _ = self.scene_head(describe(x), patches)
        current = aggregate(base)
        mean = current.mean(1, keepdim=True)
        offset = (dc-mean).clamp(-.12, .12).transpose(1, 2).unsqueeze(-1)
        diff = (curve-current+mean).clamp(-.09, .09)
        return base, offset, interpolate(x, patches[:, :, :3]/3+.45, diff)
