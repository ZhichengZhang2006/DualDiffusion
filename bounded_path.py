"""Calibrate three contrast components against the actual trajectory restorer."""
import torch
from torch.nn import functional as F

from anchors import smooth
from edge_budget import center, gray, rms
from scene_clip import tiles
from trajectory_patch import TrajectoryPatch
from water_order import WaterOrder


class BoundedPath(TrajectoryPatch, WaterOrder):
    def __init__(self):
        super().__init__()
        self.register_buffer('strengths', torch.zeros(3))

    def components(self, x):
        # TrajectoryPatch calls the shared pyramid backbone exactly once.
        base = TrajectoryPatch.forward(self, x).clamp(0, 1)
        score = self.level(self.features(tiles(x))).flatten()
        lo, hi = self.interval.unbind()
        u = ((score-lo)/(hi-lo).clamp_min(.01)).clamp(0, 1)
        amount = (.025+.975*u.square()*(3-2*u))[:, None, None, None]
        anchor = self.adjusted(x, base)-base
        y = gray(base)
        light = gray(anchor)
        low = smooth(light, 11)
        z = center(y)/rms(center(y)).clamp_min(.09)
        shoulder = .04*z.tanh()*torch.sigmoid(5*(z.abs()-1.72))
        tone = center(1.25*low+shoulder+.025*center(y))
        detail = center(1.25*(light-low))
        colour = center(1.25*(anchor-light)+.055*center(base-y))
        scale = amount*((8./255)/rms(tone+detail+colour)).clamp_max(1)
        return base, (scale*tone, scale*detail, scale*colour)

    def forward(self, x):
        base, parts = self.components(x)
        return base+sum(w*d for w,d in zip(self.strengths.unbind(), parts))


def gram(x):
    f = x.flatten(2)
    return (f @ f.transpose(1, 2))/f.size(2)


@torch.no_grad()
def calibrate(model, pairs):
    # The three directions are computed after patch correction. Only validation
    # references enter the cost and no image is selected or dropped.
    errors, structures, energy = [], [], []
    for batch in pairs.split(4):
        x, ref = batch.float().div_(255).unbind(1)
        base, parts = model.components(x)
        r = torch.stack([base-ref]+[p.expand_as(base) for p in parts], 1)
        errors.append(gram(r))
        local = r-smooth(r.flatten(0, 1), 5).reshape_as(r)
        variance = (smooth(ref.square(), 5)-smooth(ref, 5).square()).clamp_min(0)
        structures.append(gram(local/(2*variance[:, None]+.0009).sqrt()))
        energy.append(torch.cat([rms(p) for p in parts], 1).flatten(1))
    e, s = torch.cat(errors).double(), torch.cat(structures).double()
    # Bound the mean PSNR loss, mean squared error growth and local contrast
    # error. Clipping to the RGB cube cannot increase the squared error.
    axis = torch.arange(0, 1.501, .125, dtype=e.dtype)
    candidates = torch.cartesian_prod(axis, axis, axis)
    w = F.pad(candidates, (1, 0), value=1.)
    def form(mat):
        return torch.einsum('ki,nij,kj->kn', w, mat, w)
    original = e[:, 0, 0].clamp_min(1.e-10)
    changed = form(e).clamp_min(1.e-10)
    dp = -10*(changed/original).log10().mean(1)
    growth = changed.mean(1)/original.mean()-1
    local_cost = (form(s)-s[:, 0, 0]).mean(1)
    ok = (dp >= -.08) & (growth <= .018) & (local_cost <= .00085)
    # Concave utility avoids allocating the full budget to a single band.
    strength = torch.cat(energy).double().mean(0)*255
    utility = (torch.log1p(candidates*strength)*e.new_tensor([.45,.30,.25])).sum(1)
    choice = int(utility.masked_fill(~ok, -torch.inf).argmax())
    model.strengths.copy_(candidates[choice])
    return dict(validation_pairs=len(pairs), candidates=len(w), feasible=int(ok.sum()),
                strengths=model.strengths.tolist(), delta_psnr=float(dp[choice]),
                mse_growth=float(growth[choice]), structure_proxy=float(local_cost[choice]),
                average_band_rms_255=strength.tolist(), before_clipping=True)
