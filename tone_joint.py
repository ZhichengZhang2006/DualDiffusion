"""Joint restoration with image-specific rank coordinates and full-resolution detail."""
import torch
from torch import nn
from torch.nn import functional as F
from palette import PaletteStudent, LEVELS, describe
from image_features import once


@once
def coordinates(x):
    # Midpoint of each 8-bit CDF jump is invariant to the order of tied pixels.
    pix = x.flatten(2)
    bins = (pix*255).round().clamp(0, 255).long()
    hist = pix.new_zeros(len(x), 3, 256)
    hist.scatter_add_(2, bins, torch.ones_like(pix))
    cdf = (hist.cumsum(2)-.5*hist)/pix.size(2)
    return cdf.gather(2, bins).view_as(x)


class ToneJoint(PaletteStudent):
    def __init__(self):
        super().__init__()
        self.scene = nn.Sequential(nn.Linear(3*(8+2*len(LEVELS)), 96), nn.SiLU(),
                                   nn.Linear(96, 96))
        self.fuse = nn.Sequential(nn.Conv2d(44, 48, 1), nn.SiLU())
        self.context = nn.Sequential(nn.Conv2d(48, 48, 5, padding=2, groups=48),
                                     nn.SiLU(), nn.Conv2d(48, 48, 1), nn.SiLU(),
                                     nn.Conv2d(48, 48, 3, padding=2, dilation=2, groups=48),
                                     nn.SiLU(), nn.Conv2d(48, 48, 1))
        self.decode = nn.Sequential(nn.Conv2d(48, 48, 3, padding=1), nn.PixelShuffle(2))
        self.refine = nn.Sequential(nn.Conv2d(24, 24, 1), nn.SiLU(),
                                    nn.Conv2d(24, 24, 3, padding=1, groups=24), nn.SiLU(),
                                    nn.Conv2d(24, 24, 1), nn.SiLU(), nn.Conv2d(24, 3, 1))
        nn.init.normal_(self.refine[-1].weight, std=.002)
        nn.init.zeros_(self.refine[-1].bias)
        self.palette.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.palette.eval()
        return self

    def conditioning(self, descriptor):
        summary = ((descriptor-self.palette.center)/self.palette.scale).clamp(-4, 4)
        return self.palette(descriptor), self.scene(summary)

    def forward(self, x, descriptor=None):
        if descriptor is None:
            descriptor = describe(x)
        raw, decoder = self.base(x, return_decoder=True)
        s = raw.clamp(0, 1)
        std, mu = torch.std_mean(s, dim=(2, 3), unbiased=False)
        estimate, modulation = self.conditioning(descriptor)
        shift, scale = self.palette.correction(estimate, mu, std)
        tone = s+shift[:, :, None, None]+(scale-1)[:, :, None, None]*(s-mu[:, :, None, None])
        rank = coordinates(x)
        local = torch.cat([x-.5, rank-.5, tone-.5, tone-x], 1)
        coarse = F.avg_pool2d(local, 2, ceil_mode=True)
        gain, bias = modulation.chunk(2, 1)
        z = self.fuse(torch.cat([decoder, coarse], 1))
        z = z*(1+gain.tanh()[:, :, None, None])+bias[:, :, None, None]
        detail = self.decode(z+self.context(z))[..., :x.shape[-2], :x.shape[-1]]
        edit = self.refine(torch.cat([local, detail], 1))
        return tone+.1*edit


def build(root):
    from fit import load
    model = ToneJoint()
    parent = load(root/'joint/best.pt')
    model.base.load_state_dict(parent['net'])
    if (root/'palette/best.pt').exists():
        ckpt = load(root/'palette/best.pt')
        model.palette.load_state_dict({k[8:]: v for k, v in ckpt['net'].items()
                                       if k.startswith('palette.')})
    else:
        # A zero blend corresponds to the validation-selected identity.
        model.palette.load_state_dict(load(root/'palette_fit/best.pt')['net'])
    return model, parent['step']


def frequency_loss(z, y):
    # Separate local structure from global white balance. Reweight higher
    # frequencies by the local reference contrast, not by their raw amplitude.
    def center(v):
        return v-v.mean((2, 3), keepdim=True)
    def norm(v):
        a = center(v)
        return a/(a.square().mean((2, 3), keepdim=True)+.0009).sqrt()
    edge = z-y
    band = edge-F.avg_pool2d(edge, 3, 1, 1, count_include_pad=False)
    target = y-F.avg_pool2d(y, 3, 1, 1, count_include_pad=False)
    scale = (F.avg_pool2d(target.square(), 8)+.0004).sqrt()
    penalty = (F.avg_pool2d(band.abs(), 8)/scale).mean()
    return .028*F.l1_loss(norm(z), norm(y))+.045*penalty
