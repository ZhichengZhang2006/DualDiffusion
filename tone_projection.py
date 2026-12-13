"""Learn the cost of redistributing contrast among tonal and spatial bands."""
import torch
from torch import nn
from torch.nn import functional as F

from anchors import smooth
from edge_budget import gray, rms, center
from palette import describe
from pyramid_detail import PyramidDetail

WIDTH = 8


class ToneProjection(PyramidDetail):
    def __init__(self):
        super().__init__()
        self.register_buffer('coeff', torch.zeros(WIDTH))

    def directions(self, x, base):
        y = gray(base)
        dev = center(y)
        sigma = rms(dev).clamp_min(.09)
        standardized = dev/sigma
        # Smooth shoulders adapt to exposure. These edits decay near the gamut limits.
        low = -.07*torch.sigmoid(-6*(standardized+1.75))*(y/(y+.035))
        high = .07*torch.sigmoid(6*(standardized-1.75))*((1-y)/(1.035-y))
        chroma = center(base-y)
        weak = (self.anchor[:, 3:4]/rms(chroma)-1).clamp(0, 1)
        saturation = (.10+.16*weak)*chroma
        a = gray(x)
        a, b = a-smooth(a, 3), y-smooth(y, 3)
        p, q, r = smooth(torch.cat([a*a, b*b, a*b], 1), 5).chunk(3, 1)
        agreement = (r/((p+.000025)*(q+.00005)).sqrt()).clamp(0, 1)
        edge = .32*b*agreement/(1+q/.004)
        mid = smooth(y, 3)-smooth(y, 9)
        local = .24*mid/(1+smooth(mid.square(), 5)/.012)
        # Separate global contrast from shoulders, colour and local bands.
        overall = .065*dev
        novel = self.distance(describe(x))
        distance = ((novel-self.bounds[0])/(self.bounds[1]-self.bounds[0]).clamp_min(.01))
        far = distance.clamp(0, 1)[:, None, None, None].square()
        styles = (low, high, saturation, edge, local, overall,
                  far*(low+high+saturation), far*(overall+local+edge))
        return torch.stack([center(v).expand_as(base) for v in styles], 1)

    def forward(self, x):
        base = super().forward(x).clamp(0, 1)
        fields = self.directions(x, base)
        return base+(fields*self.coeff.view(1, -1, 1, 1, 1)).sum(1)


def moments(net, x, base, y):
    fields = net.directions(x, base)
    diffs = torch.cat([(base-y)[:, None], fields], 1)

    def gram(z):
        v = z.flatten(2)
        return (v @ v.transpose(1, 2))/v.size(-1)

    # Local inverse variance assigns higher cost to disturbing smooth water.
    mu = smooth(y, 5)
    var = (smooth(y*y, 5)-mu*mu).clamp_min(0)
    residual = diffs-smooth(diffs.flatten(0, 1), 5).reshape_as(diffs)
    structure = gram(residual/(2*var[:, None]+.0009).sqrt())
    # A positive inner product with the proposed colour, shoulder and detail
    # directions rewards natural variation in low-contrast outputs.
    low, high, saturation, edge, local, overall, _, _ = fields.unbind(1)
    def align(v):
        v = v.flatten(1)
        return (fields.flatten(2) @ v.unsqueeze(-1)).squeeze(-1)/v.square().sum(1, keepdim=True).clamp_min(.1)
    utility = .45*align(low+high)+.2*align(saturation)+.2*align(local+edge)+.15*align(overall)
    return gram(diffs), structure, utility


def measures(coeff, data):
    gram, texture, benefit = data
    weights = F.pad(coeff, (1, 0), value=1.)
    def change(matrix):
        new = torch.einsum('ki,nij,kj->kn', weights, matrix, weights)
        return new-matrix[:, 0, 0]
    dm = change(gram)
    mse = gram[:, 0, 0].clamp_min(1.e-9)
    dp = -10*((1+dm/mse).clamp_min(1.e-6)).log10()
    return torch.stack([dp.mean(1), 65025*dm.mean(1), change(texture).mean(1),
                        (coeff @ benefit.mean(0))], 1)
