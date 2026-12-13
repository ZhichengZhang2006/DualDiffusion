"""Predict reference band energies from neighbouring CLIP-conditioned trajectories."""
import torch

from anchors import decompose, scales, smooth
from edge_budget import center, gray, rms
from palette import describe
from relief_path import ReliefPath
from scene_clip import regions


class SupportPath(ReliefPath):
    def __init__(self):
        super().__init__()
        self.register_buffer('centroids', torch.zeros(96, 94))
        self.register_buffer('band_energy', torch.zeros(96, 4))
        self.register_buffer('density_range', torch.zeros(2))

    def coordinates_path(self, desc, cells):
        v = (self.summary(desc, cells)-self.path_center)/self.path_scale
        return v @ self.path_white

    def nearest(self, q):
        d = (q[:, None]-self.centroids).square().mean(2)
        cost, ids = d.topk(6, largest=False)
        weight = (-cost/.12).softmax(1)
        target = (self.band_energy[ids]*weight[:, :, None]).sum(1)
        return target, cost.mean(1).sqrt()

    @torch.no_grad()
    def learn_support(self, root):
        from fit import load
        def codes(split):
            scene = load(root/'scene_fit'/(split+'.pt'))
            return torch.cat([self.coordinates_path(d, p) for d, p in
                              zip(scene['desc'].split(64), scene['patches'].split(64))])
        train = codes('train')
        data = torch.load(str(root/'train.pt'), map_location='cpu', mmap=True)
        sim = data['clip'][:, 1].float() @ data['text'].float().T
        margin = sim[:, 0]-sim[:, 1:].amax(1)
        clarity = margin.argsort().argsort().float()/(len(train)-1)
        energy = torch.cat([scales(decompose(im.float()/255)).flatten(1)
                            for im in data['images'][:, 1].split(12)])
        # Cluster by the input only. For each cluster estimate log-energy
        # using reference images, with more weight on clear references.
        self.centroids.copy_(train[torch.randperm(len(train))[:len(self.centroids)]])
        for _ in range(12):
            d = torch.cdist(train, self.centroids)
            assignment = (d.argmin(1)[:, None] == torch.arange(len(self.centroids))).float()
            count = assignment.sum(0)[:, None]
            means = (assignment.T @ train)/count.clamp_min(1)
            self.centroids.copy_(torch.where(count>0, means, self.centroids))
        w = assignment*(.15+.85*clarity[:, None].square())
        log_mu = (w.T @ energy.log()+2*self.anchor.flatten().log())/(w.sum(0)[:, None]+2)
        self.band_energy.copy_(log_mu.exp())
        _, radii = self.nearest(codes('val'))
        self.density_range.copy_(torch.quantile(radii, torch.tensor([.50, .95])))
        return dict(images=len(train), groups=len(self.centroids), range=self.density_range.tolist(),
                    statistic_floats=self.centroids.numel()+self.band_energy.numel()+2)

    def directions_gradient(self, x):
        base, (signed, edge, colour) = super().directions_gradient(x)
        desc, cells = describe(x), regions(x)
        target, radius = self.nearest(self.coordinates_path(desc, cells))
        lo, hi = self.density_range.unbind()
        rarity = ((radius-lo)/(hi-lo).clamp_min(.001)).clamp(-1, 3)
        water = self.normalized(self.evidence(desc, cells))
        evidence = .45*rarity+.30*water[:, 0]+.25*water[:, 1]
        u = torch.sigmoid(6*(evidence-.70))[:, None, None, None]
        bands = decompose(base)
        # Far from the training support, shrink the estimated band energies
        # towards the pooled reference prior. Preserve the scene's mean colour.
        target = torch.lerp(target[:, :, None, None], self.anchor, .20+.65*u)
        deficit = (target/scales(bands)-1).clamp_min(0)
        low, mid, high, chroma = torch.minimum(.65*deficit, self.limits).chunk(4, 1)
        raw = gray(x)
        a, b = raw-smooth(raw, 3), bands[2]
        aa, bb, ab = smooth(torch.cat([a*a, b*b, a*b], 1), 5).chunk(3, 1)
        trust = (ab/((aa+.000025)*(bb+.00005)).sqrt()).clamp(0, 1)
        sh = trust*(mid*bands[1]+(high+.17/(1+bb/.005))*b)
        proposal = center(low*bands[0]+chroma*bands[3]+sh)
        light = gray(base)
        wide = .085*center(light)+.10*center(base-light)
        tone = proposal+.45*wide
        tone = tone*((8./255)/rms(tone)).clamp_max(1.)
        return base, (signed, (.015+.985*u)*tone, (.30+1.7*u)*(edge+.48*colour))
