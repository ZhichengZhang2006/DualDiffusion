"""Allocate contrast changes to images with stronger evidence of degradation."""
import torch

from consensus_path import ConsensusPath
from palette import describe
from scene_clip import regions
from trajectory_patch import trajectory


class ResponsePath(ConsensusPath):
    def __init__(self):
        super().__init__()
        self.register_buffer('knots', torch.zeros(2, 3))
        self.register_buffer('slope', torch.zeros(3))
        self.register_buffer('threshold', torch.zeros(1))

    def evidence(self, desc, cells):
        rgb = cells[..., :3]/3+.45
        level = self.level(self.features(rgb)).flatten()
        path = trajectory(self.scene_head, desc, cells)
        # Last three entries are four times the change in clean estimate.
        change = path[..., -3:].square().mean((1, 2)).sqrt()
        return torch.stack([level, self.distance(desc), change], 1)

    def normalized(self, e):
        lo, hi = self.knots.unbind()
        return ((e-lo)/(hi-lo).clamp_min(.0001)).clamp(-2., 3.)

    def forward(self, x):
        base, parts = self.directions(x)
        z = self.normalized(self.evidence(describe(x), regions(x)))
        response = torch.sigmoid(5*(z @ self.slope-self.threshold))
        colour = self.trust[0]*parts[0]+self.trust[1]*parts[1]
        contrast = sum(w*d for w, d in zip(self.strengths.unbind(), parts[2:]))
        return base+colour+response[:, None, None, None]*contrast
