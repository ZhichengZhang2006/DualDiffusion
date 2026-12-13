"""Predict cross-channel texture transforms independently of the colour backbone."""
import torch
from torch import nn
from torch.nn import functional as F

from palette import describe
from image_features import once
from region_diffusion import RegionDiffusion
from scene_clip import regions


def cells(x):
    return F.avg_pool2d(x, 8, 8)


def split(x):
    # Orthogonal bands on an aligned 2-, 4- and 8-pixel pyramid.
    parts = []
    for _ in range(3):
        low = F.avg_pool2d(x, 2)
        parts.append(x-F.interpolate(low, scale_factor=2, mode='nearest'))
        x = low
    return parts


def moments(bands):
    rows = []
    for level, band in enumerate(bands):
        b, c, h, w = band.shape
        k = 8 >> level
        blocks = band.unfold(2, k, k).unfold(3, k, k)
        vectors = blocks.permute(0, 2, 3, 1, 4, 5).reshape(b, -1, c, k*k)
        rows.append((vectors @ vectors.transpose(-1, -2))/(k*k))
    return torch.stack(rows, 2)


def inputs(x, energy):
    mu = cells(x).flatten(2).transpose(1, 2)
    sd, avg = torch.std_mean(x, dim=(2, 3), unbiased=False)
    local = (mu-avg[:, None])/sd[:, None].clamp_min(.03)
    scale = (energy.diagonal(dim1=-1, dim2=-2).clamp_min(0)+.00001).sqrt()
    normal = energy/(scale.unsqueeze(-1)*scale.unsqueeze(-2))
    rg, gb, br = normal[..., 0, 1], normal[..., 1, 2], normal[..., 2, 0]
    corr = torch.stack([rg, gb, br], -1)
    return torch.cat([(mu-.45)*3, local, (scale*50).log().flatten(2), corr.flatten(2)], 2)


class TextureMatrix(nn.Module):
    def __init__(self):
        super().__init__()
        self.scene = nn.Sequential(nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 32))
        self.local = nn.Sequential(nn.Linear(24, 48), nn.SiLU(), nn.Linear(48, 48))
        self.readout = nn.Sequential(nn.Linear(80, 64), nn.SiLU(), nn.Linear(64, 27))
        self.register_buffer('identity', torch.eye(3))
        nn.init.normal_(self.readout[-1].weight, std=.002)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, patches, scene):
        context = self.scene(scene)[:, None].expand(-1, patches.size(1), -1)
        features = torch.cat([self.local(patches), context], 2)
        return self.identity+2*self.readout(features).reshape(len(scene), -1, 3, 3, 3).tanh()


@once
def context(net, desc, patches):
    # The final 16 features contain the colour and predicted CLIP change codes.
    cond, _ = net.scene_head.condition(desc, patches)
    token = cond[..., :16]
    return torch.cat([token.mean(1), token.std(1, unbiased=False), cond[:, 0, -16:]], 1)


class SpectralDetail(RegionDiffusion):
    def __init__(self):
        super().__init__()
        self.texture = TextureMatrix()
        self.register_buffer('strength', torch.zeros(3))

    def bands(self, x):
        base = super().forward(x).clamp(0, 1)
        scene = context(self, describe(x), regions(x))
        return base, self.changes(x, base, scene)

    def changes(self, x, base, scene):
        raw = split(x)
        weights = self.texture(inputs(x, moments(raw)), scene)
        changes = []
        for i, (band, original) in enumerate(zip(raw, split(base))):
            k = 8 >> i
            blocks = F.pixel_unshuffle(band, k).reshape(len(x), 3, k*k, -1)
            pred = torch.einsum('bnij,bjkn->bikn', weights[:, :, i], blocks)
            pred = pred.reshape(len(x), 3*k*k, x.size(2)//8, x.size(3)//8)
            diff = F.pixel_shuffle(pred, k)-original
            changes.append(F.interpolate(diff, size=x.shape[-2:], mode='nearest'))
        return changes

    def forward(self, x):
        base, changes = self.bands(x)
        return base+sum(s*v for s, v in zip(self.strength.unbind(), changes))


class OffsetDetail(SpectralDetail):
    """Average four texture transforms without recomputing the RGB backbone."""
    def shifted(self, x):
        base = RegionDiffusion.forward(self, x).clamp(0, 1)
        scene = context(self, describe(x), regions(x))
        h, w = x.shape[-2:]
        offsets = ((0, 0), (2, 5), (5, 2), (7, 7))
        def stack(v):
            return torch.cat([F.pad(v, (j, 8-j, i, 8-i), mode='reflect') for i, j in offsets])
        changes = self.changes(stack(x), stack(base), scene.repeat(len(offsets), 1))
        return base, changes, offsets, h, w

    def bands(self, x):
        base, changes, offsets, h, w = self.shifted(x)
        aligned = []
        for band in changes:
            edit = sum(v[:, :, i:i+h, j:j+w] for v, (i, j) in
                       zip(band.chunk(len(offsets)), offsets))/len(offsets)
            aligned.append(edit-edit.mean((2, 3), keepdim=True))
        return base, aligned

    def forward(self, x):
        base, changes, offsets, h, w = self.shifted(x)
        residual = sum(s*v for s, v in zip(self.strength.unbind(), changes))
        edit = sum(v[:, :, i:i+h, j:j+w] for v, (i, j) in
                   zip(residual.chunk(len(offsets)), offsets))/len(offsets)
        return base+edit-edit.mean((2, 3), keepdim=True)


def objective(model, features, condition, stats):
    transforms = model(features, condition)
    xx, xy = stats[..., :3, :3], stats[..., :3, 3:]
    yy = stats[..., 3:, 3:].diagonal(dim1=-1, dim2=-2)
    # Exact per-cell band error from sufficient statistics, including cross-colour terms.
    var = ((transforms @ xx)*transforms).sum(-1)
    cov = (transforms*xy.transpose(-1, -2)).sum(-1)
    err = (var-2*cov+yy).clamp_min(0)
    relative = err/(var+yy+.0003)
    return (relative+45*err+.035*((var+.0001).log()-(yy+.0001).log()).abs()).mean()
