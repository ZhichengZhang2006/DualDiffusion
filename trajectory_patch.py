"""Condition aligned patch restoration on the local CLIP diffusion trajectory."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from paired_refine import PairedRefine, PatchCorrection
from palette import describe
from image_features import once
from pyramid_detail import PyramidDetail
from scene_clip import regions
from spectral_detail import context


@once
def trajectory(head, desc, patches):
    # Follow the same two rotations as the frozen RegionHead. The change
    # between clean estimates is available without a reference at inference.
    cond, _ = head.condition(desc, patches)
    z = torch.zeros_like(patches[:, :, :3])
    one = torch.ones_like(z[:, :1, :1])
    first = -head.predict(cond, z, one*0, one)
    c = math.sqrt(.5)
    mid = c*first
    last = c*(mid-head.predict(cond, mid, one*c, one*c))
    return torch.cat([cond, first, last, 4*(last-first)], -1)


class TrajectoryCorrection(PatchCorrection):
    def __init__(self):
        super().__init__()
        self.region = nn.Sequential(nn.Linear(47, 24), nn.SiLU(), nn.Linear(24, 64))
        nn.init.zeros_(self.region[-1].weight)
        nn.init.zeros_(self.region[-1].bias)

    def conditioned_stem(self, pair, scene, path, coords=None):
        interior = pair[:, :, 2:-2, 2:-2]
        mid = F.avg_pool2d(pair, 3, 1)[:, :, 1:-1, 1:-1]
        coarse = F.avg_pool2d(pair, 5, 1)
        f = torch.cat([3*(interior-.45), 16*(interior-mid), 16*(mid-coarse)], dim=1)
        field = self.region(path).transpose(1, 2).reshape(-1, 64, 8, 8)
        if coords is None:
            size = (pair.shape[-2]-10, pair.shape[-1]-10)
            field = F.interpolate(field, size=size, mode='bilinear', align_corners=False)
            field = F.pad(field, (2, 2, 2, 2), mode='replicate')
        else:
            # Sample the field at the original coordinates of this crop.
            field = F.grid_sample(field, coords, padding_mode='border', align_corners=False)
        gain, bias = (self.scene(scene)[:, :, None, None]+field).chunk(2, 1)
        return self.stem(f)*(1+.4*gain.tanh())+.3*bias

    def forward(self, pair, scene, path, coords=None):
        return .08*self.local(self.conditioned_stem(pair, scene, path, coords)).tanh()


class TrajectoryPatch(PairedRefine):
    def __init__(self):
        super().__init__()
        self.patch = TrajectoryCorrection()

    def forward(self, x):
        base = PyramidDetail.forward(self, x).clamp(0, 1)
        desc, patches = describe(x), regions(x)
        scene = context(self, desc, patches)
        path = trajectory(self.scene_head, desc, patches)
        pair = F.pad(torch.cat([x, base], 1), (5, 5, 5, 5), mode='reflect')
        return base+self.amount*self.patch(pair, scene, path)
