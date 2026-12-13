"""Use trajectory distance and edge agreement to restore contrast selectively."""
import torch
from anchors import decompose, scales, smooth
from edge_budget import gray, center
from flow_prior import FlowPrior
from image_features import shared_features
from palette import describe
from response_path import ResponsePath
from scene_clip import regions


class CurrentPath(FlowPrior):
    def __init__(self):
        super().__init__()
        self.register_buffer('clarity', torch.zeros(1, 4, 1, 1))
        self.register_buffer('transition', torch.ones(1))

    @torch.no_grad()
    def learn_clarity(self, root):
        data = torch.load(str(root/'train.pt'), map_location='cpu', mmap=True)
        scores = data['clip'].float() @ data['text'].float().T
        margin = scores[:, :, 0]-scores[:, :, 1:].amax(2)
        # Prefer high final clarity and large semantic gains over the input.
        def rank(x):
            return x.argsort().argsort().float()
        quality = rank(margin[:, 1])+.5*rank(margin[:, 1]-margin[:, 0])
        ids = quality.topk(len(quality)//3).indices
        energy = torch.cat([scales(decompose(data['images'][i, 1].float()/255))
                            for i in ids.split(16)])
        self.clarity.copy_(energy.quantile(.72, dim=0, keepdim=True))
        return dict(selected=len(ids), clarity=self.clarity.flatten().tolist())

    def severity(self, desc, cells):
        distances = self.distances(desc, self.summary(desc, cells))
        lo, hi = self.path_range.unbind()
        a, b = ((distances-lo)/(hi-lo).clamp_min(.001)).clamp(-1., 3.).unbind(1)
        return .65*a+.35*b

    def activation(self, severity):
        return .003+.997*torch.sigmoid(10*(severity-self.transition))

    def restored(self, x):
        return ResponsePath.forward(self, x)

    def fields(self, x):
        base = self.restored(x).clamp(0, 1)
        parts = decompose(base)
        lo, mid, hi, chroma = parts
        # Keep detail aligned with observed luminance, reducing amplification
        # where the two images disagree or the local signal approaches zero.
        raw = gray(x)
        edge = raw-smooth(raw, 3)
        aa, ab, bb = smooth(torch.cat([edge.square(), edge*hi, hi.square()], 1), 5).chunk(3, 1)
        trust = (ab/((aa+.000025)*(bb+.00005)).sqrt()).clamp(0, 1)
        deficit = ((self.clarity/scales(parts)-1)*.6).clamp_min(0)
        low, middle, high, colour = torch.minimum(deficit, self.limits).chunk(4, 1)
        # Use the coarser scale to vary the tone curve in shadows and highlights.
        y = gray(base)
        room = 4*y*(1-y)
        tone = center((low+.045)*lo*(.55+.45*room))
        texture = center(trust*((middle+.10)*mid+(high+.2/(1+bb/.004))*hi))
        pigment = center((colour+.045)*chroma)
        return base, (tone, texture, pigment)

    def forward(self, x):
        with shared_features():
            base, edits = self.fields(x)
            gain = self.activation(self.severity(describe(x), regions(x)))
            edit = sum(w*d for w, d in zip(self.gradient_mix.unbind(), edits))
            return base+gain[:, None, None, None]*edit

    def deploy(self, example):
        # One fixed shape per exported module. Every image remains a graph input.
        traced = torch.jit.trace(self.eval(), example, check_trace=False)
        return torch.jit.freeze(traced, optimize_numerics=False)
