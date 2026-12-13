"""Predict the reference palette from raw input statistics independently of the restorer."""
from functools import lru_cache
from image_features import once
import torch
from torch import nn
from torch.nn import functional as F
from bands import BandStudent
from anchors import SingleAnchor
from net import Student

LEVELS = [.001, .005, .01, .025, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .975, .99, .995, .999]


@lru_cache(maxsize=16)
def quantile_levels(device, dtype):
    # Keep the fixed lookup table resident for repeated CUDA inference.
    return torch.tensor(LEVELS, device=device, dtype=dtype)


@once
def describe(x):
    # Use eight-bit histograms so quantile cost is linear in pixel count.
    flat = x.flatten(2)
    bins = (flat*255).round().clamp(0, 255).long()
    hist = x.new_zeros(len(x), 3, 256)
    hist.scatter_add_(2, bins, torch.ones_like(flat))
    cdf = hist.cumsum(2)/flat.size(2)
    q = quantile_levels(x.device, x.dtype).expand(len(x), 3, -1).contiguous()
    pct = torch.searchsorted(cdf, q).float()/255
    mu = flat.mean(2, keepdim=True)
    std = flat.std(2, unbiased=False, keepdim=True).clamp_min(.008)
    normalized = (flat-mu)/std
    corr = (normalized @ normalized.transpose(1, 2))/flat.size(2)
    edges = []
    for k in (2, 8, 32):
        pooled = F.avg_pool2d(x, k, k, ceil_mode=True).flatten(2)
        contrast = pooled.std(2, unbiased=False, keepdim=True)
        edges.append(contrast/std)
    stats = torch.cat([mu, std, corr, *edges, pct, ((pct-mu)/std).clamp(-5, 5)], 2)
    return stats.flatten(1)


class Palette(nn.Module):
    def __init__(self):
        super().__init__()
        width = (8+2*len(LEVELS))*3
        self.register_buffer('center', torch.zeros(width))
        self.register_buffer('scale', torch.ones(width))
        self.register_buffer('blend', torch.zeros(2))
        self.layers = nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Dropout(.15),
                                    nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 6))

    def forward(self, f):
        v = ((f-self.center)/self.scale).clamp(-4, 4)
        mu, spread = self.layers(v).chunk(2, 1)
        return .43+.1*mu, .19+.06*spread

    def correction(self, estimate, mu, std):
        target, contrast = estimate
        shift = self.blend[0]*(target-mu).clamp(-.16, .16)
        gain = 1+self.blend[1]*(contrast/std.clamp_min(.04)-1).clamp(-.4, .4)
        return shift, gain


class PaletteStudent(nn.Module):
    parent = BandStudent

    def __init__(self):
        super().__init__()
        self.base = self.parent()
        self.palette = Palette()

    def forward(self, x):
        s = self.base(x).clamp(0, 1)
        std, mu = torch.std_mean(s, dim=(2, 3), unbiased=False)
        shift, gain = self.palette.correction(self.palette(describe(x)), mu, std)
        return s + shift[:, :, None, None] + (gain-1)[:, :, None, None]*(s-mu[:, :, None, None])


class PaletteRGB(PaletteStudent):
    parent = Student


class PaletteRank(PaletteStudent):
    parent = SingleAnchor


PALETTES = {'palette': PaletteStudent, 'palette_rgb': PaletteRGB, 'palette_rank': PaletteRank}
