"""Separate rotation-consistent luminance and colour corrections from their remainder."""
import torch
from torch.nn import functional as F

from paired_refine import PairedRefine
from palette import describe
from pyramid_detail import PyramidDetail
from scene_clip import regions
from spectral_detail import context


class OrbitRefine(PairedRefine):
    def __init__(self):
        super().__init__()
        self.register_buffer('mixing', torch.zeros(3))

    def parts_orbit(self, pair, scene):
        # Retain the same scene condition and the same backbone prediction
        # in all views. Only the local residual network sees rotations.
        aligned = []
        for k in range(4):
            rotated = torch.rot90(pair, k, (-2, -1)).contiguous(memory_format=torch.channels_last)
            edit = self.patch(rotated, scene)
            aligned.append(torch.rot90(edit, -k, (-2, -1)))
        common = sum(aligned)*.25
        lum = .299*common[:, :1]+.587*common[:, 1:2]+.114*common[:, 2:]
        return lum, common-lum, aligned[0]-common

    def forward(self, x):
        base = PyramidDetail.forward(self, x).clamp(0, 1)
        scene = context(self, describe(x), regions(x))
        pair = F.pad(torch.cat([x, base], 1), (5, 5, 5, 5), mode='reflect')
        terms = self.parts_orbit(pair, scene)
        return base+sum(w*v for w, v in zip(self.mixing.unbind(), terms))
