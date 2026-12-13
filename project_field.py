"""Project paired end-to-end residuals onto the diffusion shift and gain basis."""
import torch

from anchors import smooth
from edge_budget import center, gray, rms
from field_clip import FieldClip
from flow_prior import FlowPrior
from palette import describe
from scene_clip import regions


class FieldProjection(FlowPrior):
    def __init__(self):
        super().__init__()
        self.register_buffer('amount', torch.zeros(1))
        self.register_buffer('feature_mean', torch.zeros(1, 9, 1, 1))
        self.register_buffer('feature_std', torch.ones(1, 9, 1, 1))

    def features_field(self, clean, code):
        # Separate scene-wide shifts from spatial contrast variations.
        shift, gain = clean.chunk(2, 1)
        local = shift-shift.mean((2, 3), keepdim=True)
        margins = code[:, :, None, None].expand_as(shift)
        return torch.cat([local, gain, margins], 1)

    def design(self, clean, code):
        x = self.features_field(clean, code)
        return ((x-self.feature_mean)/self.feature_std).clamp(-3, 3)

    def solve_field(self, h, condition, source, mean):
        # This is the unmodified two-step solver used to produce bridge_fit.
        clean = FieldClip.solve_field(self, h, condition, source, mean)
        ds, dg = self.bridge(self.design(clean, condition)).chunk(2, 1)
        shift, gain = clean.chunk(2, 1)
        shift = shift.clamp(-3, 3)+self.amount*ds.clamp(-.5, .5)
        multiplier = (.25*gain.clamp(-2, 2)).exp()+self.amount*dg.clamp(-.18, .18)
        return torch.cat([shift, 4*multiplier.clamp_min(.5).log()], 1)

    def directions_gradient(self, x):
        # Refit the three restoration strengths jointly on the corrected base.
        decoded, parts = self.directions(x)
        base = (decoded+self.trust[0]*parts[0]+self.trust[1]*parts[1]).clamp(0, 1)
        desc, cells = describe(x), regions(x)
        severity = self.normalized(self.evidence(desc, cells))
        prior = self.gate(self.distances(desc, self.summary(desc, cells)))
        strength = torch.sigmoid(5*(severity @ self.slope-self.threshold))
        # Boost a novel input only when an independent water estimate agrees.
        water = torch.sigmoid(4*(.6*severity[:, 0]+.4*severity[:, 1]-.38))
        u = (water*(.28+.72*prior))[:, None, None, None]
        tone = sum(w*d for w, d in zip(self.strengths.unbind(), parts[2:]))
        tone = strength[:, None, None, None]*(.32+.68*u)*tone
        mid, fine, colour = self.integrated_gradients(x, base)
        light = gray(base)
        raw = gray(x)
        a, b = raw-smooth(raw, 3), light-smooth(light, 3)
        aa, ab, bb = smooth(torch.cat([a*a, a*b, b*b], 1), 5).chunk(3, 1)
        agree = (ab/((aa+.00003)*(bb+.00004)).sqrt()).clamp(0, 1)
        extra = agree*(.21*b/(1+bb/.005)+.12*(light-smooth(light, 9)))
        texture = center(1.65*mid+.10*fine+extra)
        pigment = center(colour+.085*(base-light)+.035*light)
        def bound(v, budget):
            return v*((budget/255)/rms(v)).clamp_max(1.)
        return base, (tone, u*bound(texture, 4.5), u*bound(pigment, 4.5))
