"""Transfer exposure-specific contrast statistics from CLIP-ranked training references."""
import torch
from torch.nn import functional as F

from anchors import decompose, scales, smooth
from edge_budget import gray, rms, center
from paired_refine import PairedRefine
from palette import describe


def pool(x):
    return F.avg_pool2d(x, 8)


def profile(v):
    lum = gray(v)
    chroma = center(v-lum)
    fine = smooth(lum, 3)
    coarse = smooth(lum, 9)
    bands = torch.cat([lum-fine, fine-coarse, chroma.square().mean(1, keepdim=True).sqrt()], 1)
    energy = (pool(bands.square())+1.e-6).sqrt()
    return pool(lum), energy, bands[:, :2], chroma


class ContrastProfile(PairedRefine):
    def __init__(self):
        super().__init__()
        self.register_buffer('reference', torch.zeros(6, 3))

    @torch.no_grad()
    def learn(self, pairs):
        # Same balanced selection rule as the global anchor. Each scene
        # contributes at most one median in each exposure band.
        refs = pairs['images'][:, 1]
        scores = pairs['clip'][:, 1].float() @ pairs['text'].float().T
        margin = scores[:, 0]-scores[:, 1:].amax(1)
        stats = torch.cat([scales(decompose(v.float()/255)) for v in refs.split(8)]).flatten(1)
        order = stats.argsort(0).argsort(0).float().mean(1)+margin.argsort().argsort().float()
        idx = order.topk(len(order)//3).indices
        rows = []
        for ids in idx.split(12):
            light, energy, _, _ = profile(refs[ids].float()/255)
            knots = []
            for j in range(6):
                mask = (light-(j+.5)/6).abs() <= .125
                samples = energy.masked_fill(~mask, float('nan')).flatten(2)
                knots.append(samples.nanmedian(2).values)
            rows.append(torch.stack(knots, 1))
        raw = torch.cat(rows)
        fallback = torch.nanmedian(raw.flatten(0, 1), dim=0).values
        target = raw.nanmedian(0).values
        self.reference.copy_(torch.where(target.isfinite(), target, fallback))
        return dict(n=len(idx), profile=self.reference.tolist(),
                    support=raw[:, :, 0].isfinite().sum(0).tolist())

    def forward(self, x):
        base = super().forward(x).clamp(0, 1)
        light, energy, bands, colour = profile(base)
        idx = (light[:, 0]*6-.5).clamp(0, 5)
        lo = idx.long().clamp_max(4)
        anchor = torch.lerp(self.reference[lo], self.reference[lo+1], (idx-lo)[..., None])
        ref = anchor.permute(0, 3, 1, 2)
        shortfall = ((ref-energy)/(ref+.003)).clamp(0, 1)
        # Saturate the gain when a patch has very little visible evidence.
        gain = shortfall*energy/(energy+.006)
        gain = F.interpolate(gain, size=x.shape[-2:], mode='bilinear', align_corners=False)
        raw = gray(x)
        f = smooth(raw, 3)
        before = torch.cat([raw-f, f-smooth(raw, 9)], 1)
        a, b, ab = smooth(torch.cat([before.square(), bands.square(), before*bands], 1), 5).chunk(3, 1)
        trust = (ab/((a+.00002)*(b+.00002)).sqrt()).clamp(0, 1)
        local = (bands*trust*(.06+.83*gain[:, :2])).sum(1, keepdim=True)
        # Emphasize the tails of weak luminance distributions. Preserve
        # the global colour estimate by centering the edits before clipping.
        u = center(gray(base))
        sigma = rms(u).clamp_min(.09)
        z = u/sigma
        strength = (.5*(self.anchor[:, :1]/sigma-1)).clamp(0, .10)
        tone = strength*u+.041*z.tanh()*torch.sigmoid(5*(z.abs()-1.85))
        edit = center(tone+local+(.035+.24*gain[:, 2:])*colour)
        d = self.distance(describe(x))
        atypical = ((d-self.bounds[0])/(self.bounds[1]-self.bounds[0]).clamp_min(.01)).clamp(0, 1)
        # For inputs near the training centre, favour the paired prediction.
        budget = (.50+3.5*atypical.square())[:, None, None, None]/255
        return self.adjust(x, base, edit*(budget/rms(edit)).clamp_max(1))

    def adjust(self, x, base, proposal):
        return base+proposal
