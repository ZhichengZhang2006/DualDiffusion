"""Predict the relative utility of colour and texture edits from diffusion states."""
import torch
from torch import nn
from torch.nn import functional as F

from anchors import smooth
from edge_budget import gray, center
from image_features import shared_features
from palette import describe
from scene_clip import regions
from slope_path import SlopePath


class ChoicePath(SlopePath):
    def __init__(self):
        super().__init__()
        self.preference = nn.Linear(101, 4)
        self.register_buffer('location', torch.zeros(101))
        self.register_buffer('spread', torch.ones(101))
        self.register_buffer('strength', torch.ones(1))
        self.register_buffer('onset', torch.ones(1))

    def choices(self, x):
        with shared_features():
            base, (tone, edge, colour) = self.fields(x)
            desc, cells = describe(x), regions(x)
            summary = self.summary(desc, cells)
            distance = self.distances(desc, summary)
            lo, hi = self.path_range.unbind()
            a, b = ((distance-lo)/(hi-lo).clamp_min(.001)).clamp(-1, 3).unbind(1)
            depth = .65*a+.35*b
            sd, mu = torch.std_mean(base, (2, 3), unbiased=False)
            features = torch.cat([summary, mu, sd, depth[:, None]], 1)
            # All actions operate on one restoration. The last two concentrate
            # on the underrepresented colour channels and on midtone detail.
            y = gray(base)
            room = (4*y*(1-y)).clamp(0, 1)
            local = y-smooth(y, 9)
            spread = sd.mean(1, keepdim=True)
            gain = (spread/sd.clamp_min(.04)-1).clamp(0, .35)[:, :, None, None]
            chroma = center((base-y)*gain*room)
            proposals = (
                1.15*tone+.3*edge,
                1.65*edge+.18*local*room,
                1.3*colour+.48*chroma,
                1.05*tone+1.45*edge+colour+.10*local*room+.22*chroma,
            )
            delta = torch.stack([v.expand_as(base) for v in proposals], 1)
            delta = .09*torch.tanh(delta/.09)
            return base, delta, features

    def selector_inputs(self, features):
        return ((features-self.location)/self.spread).clamp(-3., 3.)

    def mixture(self, features):
        logits = self.preference(self.selector_inputs(features))
        # The fifth alternative, no edit, has logit zero.
        return F.pad(logits, (0, 1)).softmax(1)[:, :4]

    def correction(self, delta, features):
        weights = self.mixture(features)
        return (weights[:, :, None, None, None]*delta).sum(1)

    def forward(self, x):
        base, delta, features = self.choices(x)
        gain = self.strength*torch.sigmoid(5*(features[:, -1]-self.onset))
        return base+gain[:, None, None, None]*self.correction(delta, features)
