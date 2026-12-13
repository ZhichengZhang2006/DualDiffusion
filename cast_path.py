"""Learn residual colour bias from the deployed compressed restorer."""
import torch
from torch import nn

from lean_path import LeanPath
from palette import describe
from scene_clip import regions
from spectral_detail import context


class CastPath(LeanPath):
    def __init__(self):
        super().__init__()
        self.register_buffer('cast_center', torch.zeros(168))
        self.register_buffer('cast_scale', torch.ones(168))
        self.cast = nn.Linear(168, 3)

    def code(self, x):
        desc = describe(x)
        cells = regions(x)
        f = ((desc-self.palette.center)/self.palette.scale).clamp(-4, 4)
        return torch.cat([self.shared(f), context(self, desc, cells), cells.mean(1)], 1)

    def normalize(self, f):
        return ((f-self.cast_center)/self.cast_scale).clamp(-4, 4)

    def forward(self, x):
        base = super().forward(x).clamp(0, 1)
        change = self.cast(self.normalize(self.code(x))).clamp(-.04, .04)
        return base+change[:, :, None, None]


@torch.no_grad()
def fit_cast(net, train, val):
    f, residual, mse = train
    net.cast_center.copy_(f.mean(0))
    net.cast_scale.copy_(f.std(0).clamp_min(.005))
    x, z = (net.normalize(v).double() for v in (f, val[0]))
    bias, energy = val[1].double(), val[2].double()
    # Target is reference minus the clipped lean image. Before the final
    # clipping operation the mean error and squared error are sufficient.
    def scores(change):
        error = energy+(change.square()-2*change*bias).mean(-1)
        psnr = -10*error.clamp_min(1.e-10).log10().mean(-1)
        cost = error.mean(-1)*65025
        return psnr, cost

    weights, labels = [], []
    x = torch.nn.functional.pad(x, (0, 1), value=1.)
    z = torch.nn.functional.pad(z, (0, 1), value=1.)
    weights.append(x.new_zeros(x.size(1), 3))
    labels.append(dict(kind='no shift'))
    inverse = (mse.double()+.00025).reciprocal()
    for mix in (0., .65):
        w = 1-mix+mix*inverse/inverse.mean()
        gram = x.T @ (w[:, None]*x)/len(x)
        target = x.T @ (w[:, None]*residual.double())/len(x)
        for strength in (.05, .5, 5., 50.):
            penalty = torch.eye(gram.size(0), dtype=x.dtype)*strength
            penalty[-1,-1] = .05
            coefficient = torch.linalg.solve(gram+penalty, target)
            light = coefficient.mean(1, keepdim=True)
            for a in (0., .4, .8, 1.):
                for b in (0., .4, .8, 1.):
                    if a == b == 0:
                        continue
                    weights.append(a*light+b*(coefficient-light))
                    labels.append(dict(mix=mix, ridge=strength, luminance=a, chroma=b))
    weights = torch.stack(weights)
    changes = (z @ weights).clamp(-.04, .04)
    psnr, cost = scores(changes)
    # Reject shifts that decrease either validation objective.
    allowed = (psnr >= psnr[0]) & (cost <= cost[0])
    index = int((psnr-.006*cost).masked_fill(~allowed, -torch.inf).argmax())
    net.cast.weight.copy_(weights[index, :-1].T)
    net.cast.bias.copy_(weights[index, -1])
    def row(i):
        return dict(**labels[i], psnr=float(psnr[i]), mse=float(cost[i]))
    return dict(n_train=len(x), n_val=len(z), candidates=len(labels), feasible=int(allowed.sum()),
                parent=row(0), selected=row(index), before_clip=True,
                validation_mean_bias_share=float(bias.square().mean()/energy.mean()))
