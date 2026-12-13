"""Apportion gradient transport by missing detail and water degradation."""
import torch
from gradient_path import GradientPath
from palette import describe
from scene_clip import regions


class SelectivePath(GradientPath):
    def __init__(self):
        super().__init__()
        self.register_buffer('gap_levels', torch.zeros(2, 3))
        self.register_buffer('cut', torch.zeros(1))

    def need(self, evidence, magnitude):
        # A large proposed gradient alone does not establish that restoration
        # is needed. Combine it with independent raw-image evidence.
        z = self.normalized(evidence)
        water = .4*z[:, :1]+.45*z[:, 1:2]+.15*z[:, 2:]
        low, high = self.gap_levels.unbind()
        deficit = ((magnitude-low)/(high-low).clamp_min(.01)).clamp(-1., 2.)
        return .65*water+.35*deficit

    def forward(self, x):
        base, fields = self.directions_gradient(x)
        size = torch.stack([v.square().mean((1, 2, 3)).sqrt() for v in fields], 1)*255
        evidence = self.evidence(describe(x), regions(x))
        need = self.need(evidence, size)
        gain = (.08+.92*torch.sigmoid(5*(need-self.cut)))*self.gradient_mix
        return base+sum(v*a[:, None, None, None] for v, a in zip(fields, gain.unbind(1)))
