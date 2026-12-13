"""Learn local RGB edge transfer conditioned on the regional diffusion path."""
import torch
from torch.nn import functional as F

from anchors import smooth
from flow_prior import FlowPrior
from palette import describe
from response_path import ResponsePath
from scene_clip import regions
from trajectory_patch import trajectory


def bands(x):
    high = x-smooth(x, 5)
    return torch.stack([x-high-smooth(x, 13), high], 1)


def samples(x):
    b, _, _, h, w = x.shape
    return x.reshape(b, 2, 3, 8, h//8, 8, w//8).permute(0, 3, 5, 1, 2, 4, 6).reshape(b*64, 2, 3, -1)


class PrismPath(FlowPrior):
    def __init__(self):
        super().__init__()
        self.register_buffer('centres', torch.zeros(32, 47))
        self.register_buffer('edge_map', torch.zeros(32, 18))

    def coordinates(self, desc, cells):
        z = trajectory(self.scene_head, desc, cells)
        return ((z-self.path_center[:47])/self.path_scale[:47]).clamp(-4., 4.)

    def distance_grid(self, z):
        return z.square().sum(-1, keepdim=True)+self.centres.square().sum(-1)-2*z@self.centres.T

    @torch.no_grad()
    def learn_transfer(self, root):
        data = torch.load(str(root/'train.pt'), map_location='cpu', mmap=True)
        device = self.edge_map.device
        scores = data['clip'].float() @ data['text'].float().T
        gain = (scores[:, :, 0]-scores[:, :, 1:].amax(-1)).diff(dim=1)
        weight = (.2+.8*torch.sigmoid(gain/gain.std().clamp_min(.001))).to(device)
        points, products = [], []
        for raw in data['images'].split(12):
            x, y = raw.to(device).float().div_(255).unbind(1)
            points.append(self.coordinates(describe(x), regions(x)).flatten(0, 1))
            a, b = samples(bands(x)), samples(bands(y))
            # Sufficient statistics of two RGB regressions per region.
            products.append((torch.cat([a, b-a], 2) @ a.transpose(-1, -2))/a.size(-1))
        z, xy = torch.cat(points), torch.cat(products)
        self.centres.copy_(z[torch.randperm(len(z), device=device)[:len(self.centres)]])
        for _ in range(8):
            indices = self.distance_grid(z).argmin(1)
            coding = (indices[:, None] == torch.arange(len(self.centres), device=device)).float()
            count = coding.sum(0)[:, None]
            self.centres.copy_(torch.where(count>0, coding.T @ z/count.clamp_min(1), self.centres))
        mix = torch.softmax(-self.distance_grid(z)/18., dim=1)*weight.repeat_interleave(64, dim=0)
        stats = ((mix.T.double() @ xy.flatten(1).double())/mix.sum(0)[:, None].clamp_min(.001))
        gram, cross = stats.view(-1, 2, 6, 3).chunk(2, 2)
        eye = torch.eye(3, device=device, dtype=gram.dtype)
        ridge = .00002+.035*gram.diagonal(dim1=-2, dim2=-1).mean(2)
        edit = torch.linalg.solve(gram+ridge[..., None, None]*eye, cross.transpose(-1, -2)).transpose(-1, -2)
        self.edge_map.copy_((eye+edit.clamp(-.65, 1.7)).flatten(1))
        return dict(regions=len(z), min_support=float(mix.sum(0).min()),
                    mean_map=self.edge_map.view(-1, 2, 3, 3).mean(0).tolist())

    def directions_gradient(self, x):
        base = ResponsePath.forward(self, x).clamp(0, 1)
        desc, cells = describe(x), regions(x)
        z = self.coordinates(desc, cells)
        mix = torch.softmax(-self.distance_grid(z)/18., dim=-1)
        maps = (mix @ self.edge_map).transpose(1, 2).reshape(len(x), 18, 8, 8)
        maps = F.interpolate(maps, size=x.shape[-2:], mode='bilinear', align_corners=False)
        target = (maps.view(len(x), 2, 3, 3, *x.shape[-2:])*bands(x).unsqueeze(2)).sum(3)
        seen = bands(base)
        # Ignore inconsistent edges and suppress large residuals on flat areas.
        dot = (seen*target).sum(2, keepdim=True)
        support = (dot.clamp_min(0)/(dot.abs()+.00006))
        residual = (.05*torch.tanh((target-seen)/.05)*support).sum(1)
        light = residual.mean(1, keepdim=True)
        mid, high, chroma = self.integrated_gradients(x, base)
        g = self.gate(self.distances(desc, self.summary(desc, cells)))[:, None, None, None]
        return base, (light, residual-light, g*(1.8*mid+high+.65*chroma))
