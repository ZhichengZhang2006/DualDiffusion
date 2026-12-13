"""Match CLIP-ranked reference gradients and integrate consistent changes."""
import math

import torch
from torch.nn import functional as F

from anchors import smooth
from response_path import ResponsePath

BINS = 512


def differences(x):
    return torch.cat([x.diff(dim=3).flatten(2), x.diff(dim=2).flatten(2)], 2)


def distribution(delta):
    # A square-root axis allocates more resolution to faint edges.
    which = ((delta.abs()*.5).sqrt()*BINS).long().clamp(0, BINS-1)
    hist = delta.new_zeros(len(delta), 3, BINS)
    hist.scatter_add_(2, which, torch.ones_like(delta))
    return hist/delta.size(2), which


def integrate(rhs, penalty):
    # Even extension implements a zero normal derivative at each image edge.
    h, w = rhs.shape[-2:]
    def eigen(k, n):
        return 2-2*(torch.arange(k, device=rhs.device, dtype=rhs.dtype)*(math.pi/n)).cos()
    if rhs.is_cuda:
        # The same Neumann operator is diagonal in an orthonormal DCT-II
        # basis. Use dense products on virtual GPUs without working cuFFT.
        def basis(n):
            k = torch.arange(n, dtype=torch.float64, device=rhs.device)
            mat = torch.cos((math.pi/n)*k[:, None]*(k[None, :]+.5))*math.sqrt(2/n)
            mat[0].mul_(math.sqrt(.5))
            return mat.to(rhs.dtype)
        left = basis(h)
        right = left if w == h else basis(w)
        denom = penalty+eigen(h, h)[:, None]+eigen(w, w)[None, :]
        freq = (left @ rhs @ right.T)/denom
        return left.T @ freq @ right
    ext = torch.cat([rhs, rhs.flip(-1)], -1)
    ext = torch.cat([ext, ext.flip(-2)], -2)
    denom = penalty+eigen(2*h, h)[:, None]+eigen(w+1, w)[None, :]
    field = torch.fft.irfft2(torch.fft.rfft2(ext)/denom, s=(2*h, 2*w))
    return field[:, :, :h, :w]


class GradientPath(ResponsePath):
    def __init__(self):
        super().__init__()
        basis = torch.tensor([[1., 1., 1.], [1., -1., 0.], [1., 1., -2.]])
        self.register_buffer('basis', F.normalize(basis, dim=1))
        self.register_buffer('reference', torch.zeros(3, BINS+1))
        self.register_buffer('gradient_mix', torch.zeros(3))

    def transform(self, x):
        return (self.basis @ x.flatten(2)).reshape_as(x)

    @torch.no_grad()
    def learn_gradients(self, root):
        src = torch.load(str(root/'train.pt'), map_location='cpu', mmap=True)
        sim = src['clip'][:, 1].float() @ src['text'].float().T
        score = sim[:, 0]-sim[:, 1:].amax(1)
        ids = score.topk(len(score)//3).indices
        out = []
        for ix in ids.split(8):
            ref = src['images'][ix, 1].float()/255
            hist, _ = distribution(differences(self.transform(ref)))
            cdf = hist.cumsum(2)
            axis = torch.linspace(0, 1, BINS+1).expand(len(ix), 3, -1).contiguous()
            q = torch.searchsorted(cdf, axis).clamp_max(BINS-1)
            out.append(2*((q+.5)/BINS).square())
        # Robustly estimate the reference quantile curves across images.
        self.reference.copy_(torch.cat(out).quantile(.65, dim=0))
        return dict(n_train=len(score), selected=len(ids), median_gradient=self.reference[:, BINS//2].tolist())

    def directions_gradient(self, x):
        base = super().forward(x).clamp(0, 1)
        return base, self.integrated_gradients(x, base)

    def integrated_gradients(self, x, base):
        h, w = x.shape[-2:]
        edges = differences(self.transform(base))
        raw = differences(self.transform(x))
        hist, ix = distribution(edges)
        pos = ((hist.cumsum(2)-hist*.5)*BINS).clamp(0, BINS)
        j = pos.long().clamp_max(BINS-1)
        table = self.reference.expand(len(x), -1, -1)
        goal = torch.lerp(table.gather(2, j), table.gather(2, j+1), pos-j)
        gap = (goal.gather(2, ix)-edges.abs()).clamp_min(0)
        # Only transfer an edge with matching sign and support in the input.
        trust = (edges*raw).clamp_min(0)
        trust = trust/(trust+(.004**2))
        change = edges.sign()*torch.minimum(gap, .85*edges.abs())*trust
        dx, dy = change.split([h*(w-1), (h-1)*w], 2)
        dx, dy = dx.reshape(-1, 3, h, w-1), dy.reshape(-1, 3, h-1, w)
        rhs = (F.pad(dx, (1, 0))-F.pad(dx, (0, 1))+
               F.pad(dy, (0, 0, 1, 0))-F.pad(dy, (0, 0, 0, 1)))
        edit = integrate(rhs, .12).clamp(-.055, .055)
        light = edit[:, :1]/math.sqrt(3)
        colour = (self.basis[1:].T @ edit[:, 1:].flatten(2)).reshape_as(base)
        mid = smooth(light, 5)
        return mid, light-mid, colour

    def forward(self, x):
        base, edits = self.directions_gradient(x)
        return base+sum(w*d for w, d in zip(self.gradient_mix.unbind(), edits))
