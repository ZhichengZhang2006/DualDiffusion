"""Predict a spatial error field conditioned on the raw and restored images."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from palette import describe
from pyramid_detail import PyramidDetail, resize
from scene_clip import regions
from spectral_detail import context


def signals(raw, restored):
    # First-order change and local dispersion of the actual restoration.
    r, s = raw[:, :, :3], restored[:, :, :3]
    d = s-r
    return torch.cat([raw, restored, d, d-d.mean(1, keepdim=True)], 2)


def maps(z):
    # Different scales for scene bias and local departures.
    avg = z.mean(1, keepdim=True)
    return .05*avg, .032*(z-avg)


class ErrorHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(42, 32), nn.SiLU(), nn.Linear(32, 24))
        self.scene = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 16))
        self.velocity = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, feat, scene, target=None):
        global_code = self.scene(scene)[:, None].expand(-1, feat.size(1), -1)
        h = torch.cat([self.local(feat), global_code], 2)
        def predict(z, a, b):
            extra = torch.cat([z.mean(1, keepdim=True), a, b], dim=2)
            return self.velocity(torch.cat([h, z, extra.expand(-1, z.size(1), -1)], 2))
        zero = torch.zeros_like(feat[:, :, :3])
        one = torch.ones_like(feat[:, :1, :1])
        half = math.sqrt(.5)
        middle = -half*predict(zero, one*0, one)
        pred = half*(middle-predict(middle, one*half, one*half))
        if target is None:
            return maps(pred)
        dc = target.mean(1, keepdim=True)
        clean = dc/.05+(target-dc)/.032
        angle = torch.rand_like(one)*math.pi/2
        a, b = angle.cos(), angle.sin()
        eps = torch.randn_like(clean)
        v = predict(a*clean+b*eps, a, b)
        mean, field = maps(pred)
        return mean, field, F.smooth_l1_loss(v, a*eps-b*clean)


class ErrorDiffusion(PyramidDetail):
    def __init__(self):
        super().__init__()
        self.error = ErrorHead()
        self.register_buffer('correction', torch.zeros(2))

    def forward(self, x):
        base = super().forward(x).clamp(0, 1)
        raw = regions(x)
        scene = context(self, describe(x), raw)
        mu, local = self.error(signals(raw, regions(base)), scene)
        bias = mu.transpose(1, 2).unsqueeze(-1)
        field = resize(local.transpose(1, 2).reshape(-1, 3, 8, 8), x.shape[-2:])
        return base+self.correction[0]*bias+self.correction[1]*field
