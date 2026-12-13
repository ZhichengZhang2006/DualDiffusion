"""Diffuse the high-frequency error remaining after the direct patch prediction."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from choice_path import ChoicePath
from trajectory_patch import TrajectoryCorrection


def highpass(x):
    return x-F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)


class DetailVelocity(TrajectoryCorrection):
    scale = .02

    def __init__(self):
        super().__init__()
        self.features = nn.Conv2d(24, 4, 1)
        self.velocity = nn.Sequential(nn.Conv2d(9, 6, 1), nn.SiLU(), nn.Conv2d(6, 3, 1))
        # The initial two rotations add exactly zero to the parent prediction.
        nn.init.zeros_(self.velocity[-1].weight)
        nn.init.zeros_(self.velocity[-1].bias)

    def predict(self, condition, state, a, b):
        time = torch.cat([a, b], 1).expand(-1, -1, *state.shape[-2:])
        return self.velocity(torch.cat([condition, state, time], 1))

    def solve(self, condition):
        one = condition.new_ones(len(condition), 1, 1, 1)
        c = math.sqrt(.5)
        origin = torch.zeros_like(condition[:, :3])
        halfway = -c*self.predict(condition, origin, one*0, one)
        clean = c*(halfway-self.predict(condition, halfway, c*one, c*one))
        return self.scale*highpass(2.5*torch.tanh(clean/2.5))

    def forward(self, pair, scene, path, coords=None, reference=None, amount=None):
        h = self.conditioned_stem(pair, scene, path, coords)
        for layer in self.local[:-1]:
            h = layer(h)
        direct = .08*self.local[-1](h).tanh()
        condition = self.features(h[:, :, 1:-1, 1:-1])
        detail = self.solve(condition)
        if reference is None:
            return direct+detail
        base = pair[:, 3:, 5:-5, 5:-5]
        with torch.no_grad():
            # The target tracks the remaining error, excluding broad colour drift.
            error = reference-(base+amount*direct).clamp(0, 1)
            clean = (highpass(error)/(self.scale*amount.clamp_min(.1))).clamp(-3, 3)
            theta = torch.rand(len(h), 1, 1, 1, device=h.device)*(math.pi/2)
            a, b = theta.cos(), theta.sin()
            noise = torch.randn_like(clean)
        velocity = self.predict(condition, a*clean+b*noise, a, b)
        diffusion = (velocity-(a*noise-b*clean)).square().mean((1, 2, 3))
        return base+amount*(direct+detail), diffusion, detail


class BandPath(ChoicePath):
    def __init__(self):
        super().__init__()
        self.patch = DetailVelocity()
