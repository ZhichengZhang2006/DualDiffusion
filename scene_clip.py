"""Separate scene colour from zero-mean local colour changes."""
import torch
from torch import nn
from torch.nn import functional as F

from palette import describe
from image_features import once
from scale_clip import AdaptiveAnchor


def tiles(x):
    return F.adaptive_avg_pool2d(x, (8, 8)).flatten(2).transpose(1, 2)


@once
def regions(x, aggregate=tiles):
    # Globally normalized local moments, cross-channel correlations and chroma.
    mu, var2, cross = aggregate(torch.cat([x, x*x, x*x.roll(1, 1)], 1)).chunk(3, 2)
    var = (var2-mu.square()).clamp_min(0)
    std = (var+.0004).sqrt()
    cov = cross-mu*mu.roll(1, 2)
    contrast = (var2.mean(1, keepdim=True)-mu.mean(1, keepdim=True).square()).clamp_min(0)
    norm = (mu-mu.mean(1, keepdim=True))/(contrast+.0016).sqrt()
    chroma = mu-mu.mean(2, keepdim=True)
    return torch.cat([(mu-.45)*3, std*6, cov/(std*std.roll(1, 2)), norm,
                      chroma*4, std/(contrast+.0016).sqrt()], 2)


class SceneHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center', torch.zeros(138))
        self.register_buffer('scale', torch.ones(138))
        self.register_buffer('identity', torch.eye(3))
        self.local = nn.Sequential(nn.Linear(18, 20), nn.SiLU(), nn.Linear(20, 16), nn.SiLU())
        self.attention = nn.Linear(16, 3)
        self.hist = nn.Sequential(nn.Linear(46, 12), nn.SiLU(), nn.Dropout(.06))
        self.readout = nn.Sequential(nn.Linear(37, 16), nn.SiLU())
        self.colour = nn.Linear(16, 1)
        self.query = nn.Linear(16, 16)
        self.spatial = nn.Linear(16, 3)

    def forward(self, desc, patches):
        f = ((desc-self.center)/self.scale).clamp(-4, 4).reshape(-1, 3, 46)
        token = self.local(patches)
        weights = self.attention(token).softmax(1)
        pooled = weights.transpose(1, 2) @ token
        raw = desc.reshape(-1, 3, 46)
        means = (raw[:, :, 0]-.45)*3
        context = torch.cat([pooled, self.hist(f), self.identity.expand(len(f), -1, -1),
                             means[:, None].expand(-1, 3, -1),
                             (raw[:, :, 1]*5)[:, None].expand(-1, 3, -1)], 2)
        hidden = self.readout(context)
        dc = .43+.12*self.colour(hidden).transpose(1, 2)
        local = (token @ self.query(hidden).transpose(1, 2))*.25+self.spatial(token)
        spatial = patches[:, :, :3]/3+.12*local
        spatial = spatial-spatial.mean(1, keepdim=True)
        return dc, spatial, pooled.flatten(1)


def similarity(z):
    z = F.normalize(z-z.mean(0, keepdim=True), dim=1, eps=1.e-5)
    return z @ z.T


class SceneClip(AdaptiveAnchor):
    def __init__(self):
        super().__init__()
        self.scene_head = SceneHead()
        self.register_buffer('mix', torch.zeros(2))

    def parts(self, x):
        base = super().forward(x).clamp(0, 1)
        dc, spatial, _ = self.scene_head(describe(x), regions(x))
        current = tiles(base)
        avg = current.mean(1, keepdim=True)
        offset = (dc-avg).clamp(-.12, .12).transpose(1, 2).unsqueeze(-1)
        regional = (spatial-current+avg).clamp(-.09, .09)
        residual = F.interpolate(regional.transpose(1, 2).reshape(len(x), 3, 8, 8),
                                 size=x.shape[-2:], mode='bilinear', align_corners=False)
        return base, offset, residual-residual.mean((2, 3), keepdim=True)

    def forward(self, x):
        base, dc, spatial = self.parts(x)
        return base+self.mix[0]*dc+self.mix[1]*spatial


class SceneViews(SceneClip):
    """Add only the signed luminance detail shared by all views and the input."""
    def forward(self, x):
        views = torch.cat([x, x.flip(-1), x.flip(-2), x.flip((-1, -2))])
        a, b, c, d = super().forward(views).chunk(4)
        aligned = torch.stack([a, b.flip(-1), c.flip(-2), d.flip((-1, -2))], 1)
        mean = aligned.mean(1)
        rgb = torch.cat([aligned, x[:, None]], 1)
        gray = .299*rgb[:, :, 0]+.587*rgb[:, :, 1]+.114*rgb[:, :, 2]
        edge = gray-F.avg_pool2d(gray, 3, stride=1, padding=1, count_include_pad=False)
        lo, hi = torch.aminmax(edge, dim=1, keepdim=True)
        common = lo.clamp_min(0)+hi.clamp_max(0)
        energy = F.avg_pool2d(common.square(), 5, stride=1, padding=2, count_include_pad=False)
        gain = .18*(energy/(energy+.00004))/(1+energy/.004)
        detail = gain*common
        return mean+detail-detail.mean((2, 3), keepdim=True)
