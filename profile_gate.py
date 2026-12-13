"""Use training-distribution statistics to control exposure-profile corrections."""
import torch
from torch.nn import functional as F

from contrast_profile import ContrastProfile
from edge_budget import gray, center, rms
from palette import describe


def texture(x):
    # Statistics of scale ratios, colour coherence and texture concentration.
    blocks = []
    for size in (2, 4, 8, 16):
        low = F.avg_pool2d(x, size)
        residual = x-F.interpolate(low, size=x.shape[2:], mode='nearest')
        energy = F.avg_pool2d(residual.square(), 16)
        std = (energy+.000025).sqrt()
        mean = std.mean((2, 3))
        concentration = std.std((2, 3), unbiased=False)/mean
        cross = (residual*residual.roll(1, 1)).mean((2, 3))
        scale = (energy.mean((2, 3))+.000025).sqrt()
        corr = cross/(scale*scale.roll(1, 1))
        blocks.extend([mean.log(), concentration, corr])
    return torch.cat(blocks, 1)


class ProfileGate(ContrastProfile):
    def __init__(self):
        super().__init__()
        self.register_buffer('texture_mean', torch.zeros(36))
        self.register_buffer('transform', torch.eye(36))
        self.register_buffer('cutoffs', torch.zeros(2))

    def rarity(self, desc, features):
        tex = ((features-self.texture_mean) @ self.transform).norm(dim=1)
        return (.5*tex.square()/36+.5*self.distance(desc).square()/138).sqrt()

    @torch.no_grad()
    def calibrate_profile(self, root):
        from fit import load
        def extract(split):
            data = load(root/(split+'.pt'))['images']
            return torch.cat([texture(a.float()/255) for a in data[:, 0].split(12)])
        train = extract('train')
        self.texture_mean.copy_(train.mean(0))
        sd = train.std(0).clamp_min(.02)
        z = (train-self.texture_mean)/sd
        cov = z.T @ z/(len(z)-1)
        lower = torch.linalg.cholesky(cov+.08*torch.eye(36))
        self.transform.copy_(torch.linalg.inv(lower).T/sd[:, None])
        # Calibrate the tail on held-out inputs without accessing references.
        desc = load(root/'val_palette.pt')[0]
        v = self.rarity(desc, extract('val'))
        self.cutoffs.copy_(torch.quantile(v, torch.tensor([.86, .985])))
        return dict(n=len(v), cutoffs=self.cutoffs.tolist(), calibration='validation inputs')

    def adjust(self, x, base, proposal):
        d = self.rarity(describe(x), texture(x))
        u = ((d-self.cutoffs[0])/(self.cutoffs[1]-self.cutoffs[0]).clamp_min(.01)).clamp(0, 1)
        tail = (u.square()*(3-2*u))[:, None, None, None]
        lum = gray(base)
        spread = rms(center(lum))
        deficit = (self.anchor[:, :1]/spread.clamp_min(.08)-1).clamp(0, .6)
        # Give low-contrast scenes extra room near highlights and shadows.
        colour = center(base-lum)
        v = center(lum)/spread.clamp_min(.09)
        edge = v.tanh()*torch.sigmoid(5*(v.abs()-1.75))
        extra = center((.015+.045*deficit)*edge+.06*colour)
        change = tail*(1.25*proposal+extra)
        return base+change*((6./255)/rms(change)).clamp_max(1)
