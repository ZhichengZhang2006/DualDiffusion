"""Slice a learned bilateral correction using the incoming image as a guide."""
import torch
from torch import nn
from torch.nn import functional as F

from anchors import decompose, scales, smooth
from field_clip import FieldClip
from palette import describe


class GridClip(FieldClip):
    def __init__(self):
        super().__init__()
        self.grid = nn.Sequential(nn.Conv2d(41, 32, 1), nn.SiLU(),
                                  nn.Conv2d(32, 32, 3, padding=1, groups=32),
                                  nn.SiLU(), nn.Conv2d(32, 32, 1), nn.SiLU(),
                                  nn.Conv2d(32, 24, 1))
        nn.init.normal_(self.grid[-1].weight, std=.002)
        nn.init.zeros_(self.grid[-1].bias)

    def refine_field(self, image, rank, features, field, condition):
        code = condition[:, :, None, None].expand(-1, -1, *field.shape[2:])
        v = torch.cat([features, field, code], 1)
        grid = self.grid(v).unflatten(1, (3, 8))
        # A zero-mean range axis leaves the shared shift to the diffusion head.
        grid = .08*grid.tanh()
        grid = grid-grid.mean(2, keepdim=True)
        n, _, h, w = image.shape
        gray = .25*rank[:, 0]+.5*rank[:, 1]+.25*rank[:, 2]
        def axis(k):
            return (torch.arange(k, device=image.device, dtype=image.dtype)+.5)*(2/k)-1
        y, x = torch.meshgrid(axis(h), axis(w), indexing='ij')
        coords = torch.stack([x.expand(n, -1, -1), y.expand(n, -1, -1),
                              (gray-.5)*1.75], -1)
        detail = F.grid_sample(grid, coords.unsqueeze(1), mode='bilinear',
                               padding_mode='border', align_corners=False)
        return image+detail.squeeze(2)


def build(root):
    from fit import load
    net = GridClip()
    parent = load(root/'field_clip/best.pt')
    net.load_state_dict(dict(parent['net'], **{'grid.'+key: v for key, v in
                                               net.grid.state_dict().items()}))
    return net, parent['step']


def shift_main(x, y, descriptor):
    # Change the phase relative to the 8x8 grid. Auxiliary examples retain
    # pixel correspondence with their cached local teacher corrections.
    i, j = torch.randint(9, (2,)).tolist()
    h, w = x.shape[-2:]
    xy = torch.cat([x[:-2], y[:-2]], 1)
    a, b = F.pad(xy, (4, 4, 4, 4), mode='reflect')[:, :, i:i+h, j:j+w].chunk(2, 1)
    return (torch.cat([a, x[-2:]]), torch.cat([b, y[-2:]]),
            torch.cat([describe(a), descriptor[-2:]]))


def contrast_loss(z, y):
    # Compare RMS contrast on the native and half-resolution luminance images.
    v = .299*(z[:, :1])+.587*z[:, 1:2]+.114*z[:, 2:]
    ref = .299*y[:, :1]+.587*y[:, 1:2]+.114*y[:, 2:]
    stack = torch.cat([v, ref], 1)
    total = 0.
    for _ in range(2):
        detail = stack-smooth(stack, 3)
        rms = (F.avg_pool2d(detail.square(), 8)+.0001).sqrt()
        pred, target = rms.chunk(2, 1)
        total = total+(pred.log()-target.log()).abs().mean()
        stack = F.avg_pool2d(stack, 2)
    return total


class GridAnchor(GridClip):
    """Independent inference variant with training-only contrast anchors."""
    def __init__(self):
        super().__init__()
        self.register_buffer('anchor', torch.ones(1, 4, 1, 1))
        self.register_buffer('limits', torch.tensor([.07, .18, .15, .11]).view(1, 4, 1, 1))

    def forward(self, x):
        s = super().forward(x).clamp(0, 1)
        return self.adjusted(x, s)

    def adjusted(self, x, s):
        parts = decompose(s)
        amount = (.5*(self.anchor/scales(parts)-1)).clamp_min(0)
        low, mid, high, colour = torch.minimum(amount, self.limits).chunk(4, 1)
        a = .299*x[:, :1]+.587*x[:, 1:2]+.114*x[:, 2:]
        a = a-smooth(a, 3)
        b = parts[2]
        aa, bb, ab = smooth(torch.cat([a*a, b*b, a*b], 1), 5).chunk(3, 1)
        trust = (ab/((aa+.000025)*(bb+.00005)).sqrt()).clamp(0, 1)
        extra = .15/(1+bb/.005)
        detail = trust*(mid*parts[1]+(high+extra)*b)
        return s+low*parts[0]+colour*parts[3]+detail-detail.mean((2, 3), keepdim=True)


MODES = {'grid_clip': GridClip, 'grid_anchor': GridAnchor}


@torch.no_grad()
def evaluate_anchor(domain):
    from fit import load, setup, write, measure
    from pairs import ROOT, save
    root = ROOT/domain
    out = root/'grid_anchor'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    setup()
    torch.set_num_threads(2)
    parent = load(root/'grid_clip/best.pt')
    anchor = load(root/'anchor_rank/best.pt')['net']['anchor']
    net = GridAnchor().eval()
    net.load_state_dict(dict(parent['net'], anchor=anchor, limits=net.limits))
    step = parent['step']
    save(dict(net=net.state_dict(), step=step), out/'best.pt')
    write(dict(source='grid_clip', step=step, steps=step, device='cpu'), out/'progress.json')
    net.to(memory_format=torch.channels_last)
    result = dict(step=step, **measure(net, load(root/'test.pt')['images']))
    write(result, out/'test.json')
    print(domain, 'grid_anchor', result, flush=True)


if __name__ == '__main__':
    import sys
    evaluate_anchor(sys.argv[1])
