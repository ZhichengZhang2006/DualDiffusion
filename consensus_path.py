"""Learn when the two diffusion estimates can correct a decoded scene."""
import torch
from torch import nn
from torch.nn import functional as F

from graph_path import GraphPath
from palette import describe
from scene_clip import regions, tiles
from trajectory_patch import TrajectoryPatch, trajectory


def split_votes(head, desc, patches, output):
    path = trajectory(head, desc, patches)
    clean = path[..., -9:-3]
    mean = clean.mean(1, keepdim=True)
    raw = patches[..., :3]/3+.45
    diff = (raw-output).repeat(1, 1, 2)+.15*mean+.06*(clean-mean)
    bias = diff.mean(1, keepdim=True)
    return bias, diff-bias


class ConsensusPath(GraphPath):
    def __init__(self):
        super().__init__()
        self.vote = nn.Parameter(torch.zeros(2, 6, 3))
        self.register_buffer('trust', torch.zeros(2))

    @torch.no_grad()
    def fit_votes(self, root):
        from fit import load
        src = load(root/'scene_fit/train.pt')
        error = load(root/'error_diffusion/train.pt')[2]
        base = src['target']-error
        # Aggregate in blocks to limit the size of the 64-by-64 attention maps.
        parts = [split_votes(self.scene_head, *v)
                 for v in zip(src['desc'].split(64), src['patches'].split(64), base.split(64))]
        dc = error.mean(1, keepdim=True)
        weight = (.4+.6/(.4+error.square().mean((1, 2), keepdim=True)/.0015)).double()
        stats = []
        for i, (xs, y) in enumerate(zip(zip(*parts), (dc, error-dc))):
            x = torch.cat(xs).double()
            gram = (x.transpose(1, 2) @ (weight*x)).sum(0)
            cross = (x.transpose(1, 2) @ (weight*y)).sum(0)
            ridge = .04*gram.trace()/6+1.e-6
            self.vote[i].copy_(torch.linalg.solve(gram+ridge*torch.eye(6), cross))
            pred = x @ self.vote[i].double()
            stats.append(dict(before=float(y.square().mean()*65025),
                              after=float((pred-y).square().mean()*65025)))
        return dict(training_images=len(base), training_proxy=stats)

    def directions(self, x):
        base = TrajectoryPatch.forward(self, x).clamp(0, 1)
        bias, local = split_votes(self.scene_head, describe(x), regions(x), tiles(base))
        a = (bias @ self.vote[0]).clamp(-.035, .035).transpose(1, 2).unsqueeze(-1)
        b = (local @ self.vote[1]).clamp(-.04, .04).transpose(1, 2).reshape(-1, 3, 8, 8)
        b = F.interpolate(b, size=x.shape[-2:], mode='bilinear', align_corners=False)
        b = b-b.mean((2, 3), keepdim=True)
        return base, (a, b, *self.radiance(x, base))

    def forward(self, x):
        base, parts = self.directions(x)
        weights = torch.cat([self.trust, self.strengths])
        return base+sum(w*d for w, d in zip(weights.unbind(), parts))
