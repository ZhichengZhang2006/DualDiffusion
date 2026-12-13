"""Refine the spatial diffusion solver with CLIP-conditioned trajectory differences."""
import math
import torch
from torch import nn
from response_path import ResponsePath


class BridgePath(ResponsePath):
    def __init__(self):
        super().__init__()
        self.bridge = nn.Conv2d(9, 6, 1)
        nn.init.zeros_(self.bridge.weight)
        nn.init.zeros_(self.bridge.bias)

    def rollout(self, h, condition):
        one = h.new_ones(len(h), 1, 1, 1)
        mid = one*math.sqrt(.5)
        first = -self.predict(h, condition, torch.zeros_like(h[:, :6]), one*0, one)
        half = mid*first
        clean = mid*(half-self.predict(h, condition, half, mid, mid))
        # Couple each local change in colour shift and log contrast to the
        # predicted change in three CLIP text margins for this image.
        semantic = condition[:, :, None, None].expand(-1, -1, *h.shape[2:])
        update = self.bridge(torch.cat([clean-first, semantic], 1))
        return clean+.4*update.tanh()

    def solve_field(self, h, condition, source, mean):
        return self.rollout(h, condition)
