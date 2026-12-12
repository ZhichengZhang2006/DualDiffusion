"""Learn local corrections in percentile coordinates, preserving a global colour estimate."""
import argparse
import fcntl
import torch
from torch import nn
from torch.nn import functional as F
from bands import expand, mean, moments
from palette import PaletteRank, PaletteRGB, describe, LEVELS
from fit import load, setup
from pairs import ROOT, save


def inputs(f, x, s, stats):
    # f contains only raw-image descriptors. stats has [ss, xx, sx] for two scales.
    q = f.reshape(len(x), 3, -1)[:, :, 8:8+len(LEVELS)]
    nodes = q.unsqueeze(-1).unsqueeze(-1)
    ranks = x.new_tensor(LEVELS)
    w = (ranks[1:]-ranks[:-1]).view(1, 1, -1, 1, 1)
    t = (x.unsqueeze(2)-nodes[:, :, :-1])/(nodes[:, :, 1:]-nodes[:, :, :-1]).clamp_min(.004)
    cdf = (t.clamp(0, 1)*w).sum(2)
    stretch = (x-nodes[:, :, 2])/(nodes[:, :, -3]-nodes[:, :, 2]).clamp_min(.04)
    z = torch.cat([x, s], 1)
    sigma, mu = torch.std_mean(z, dim=(2, 3), unbiased=False, keepdim=True)
    energy = (stats[:, :, :2].clamp_min(0)+.00001).sqrt()
    corr = stats[:, :, 2]/energy.prod(2)
    return torch.cat([(z-.5)*3, (z-mu)/sigma.clamp_min(.025), (cdf-.5)*3,
                      (stretch.clamp(-1, 2)-.5)*3, energy.flatten(1, 3)*10,
                      corr.flatten(1, 2)], 1)


class SpatialHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(36, 48, 1), nn.SiLU(), nn.Conv2d(48, 48, 1), nn.SiLU())
        self.scene = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 32))
        self.local = nn.Sequential(nn.Conv2d(80, 48, 3, padding=1, padding_mode='replicate'),
                                   nn.SiLU(), nn.Conv2d(48, 48, 1), nn.SiLU(), nn.Conv2d(48, 15, 1))
        nn.init.normal_(self.local[-1].weight, std=.002)
        nn.init.zeros_(self.local[-1].bias)

    def forward(self, z):
        h = self.stem(z)
        desc = torch.cat([h.mean((2, 3)), h.std((2, 3), unbiased=False)], 1)
        code = self.scene(desc)[:, :, None, None].expand(-1, -1, *h.shape[-2:])
        d = self.local(torch.cat([h, code], 1)).tanh()
        offset = d[:, :3]
        return .12*(offset-offset.mean((2, 3), keepdim=True)), .85*d[:, 3:].unflatten(1, (2, 2, 3))


def calibrate(palette, f, mu, std, base):
    shift, gain = palette.correction(palette(f), mu, std)
    return (base-mu[:, :, None, None])*gain[:, :, None, None]+(mu+shift)[:, :, None, None], gain


class SpatialPalette(PaletteRank):
    def __init__(self):
        super().__init__()
        self.spatial = SpatialHead()

    def restore(self, x):
        raw = self.base(x).clamp(0, 1)
        sigma, mu = torch.std_mean(raw, dim=(2, 3), unbiased=False)
        f = describe(x)
        s, _ = calibrate(self.palette, f, mu, sigma, raw)
        pair = torch.cat([s, x], 1)
        mid = mean(pair, 4)
        coarse = mean(mid, 4)
        def product(v):
            a, b = v.chunk(2, 1)
            return torch.cat([a*a, b*b, a*b], 1)
        avg = mean(product(mid), 4)
        bands = torch.stack([mean(product(pair), 16)-avg, avg-product(coarse)], 1).unflatten(2, (3, 3))
        a, b = coarse.chunk(2, 1)
        offset, coeff = self.spatial(inputs(f, b, a, bands))
        size = s.shape[-2:]
        low, middle = expand(coarse, size), expand(mid, size)
        out = s+expand(offset, size)
        for i, band in enumerate([pair-middle, middle-low]):
            out = out + sum((band*expand(coeff[:, i].flatten(1, 2), size)).chunk(2, 1))
        # Interpolation and the non-constant gains can shift the spatial mean.
        return s, out+(s-out).mean((2, 3), keepdim=True)

    def forward(self, x):
        return self.restore(x)[1]


class SpatialRGB(SpatialPalette):
    parent = PaletteRGB.parent


class Preserve(SpatialPalette):
    """Keep a spatial correction only to the extent it preserves local contrast."""
    @staticmethod
    def constrain(old, proposed, k):
        def energy(z):
            return mean(z.square().mean(1, keepdim=True), k)
        ref, value = energy(old), energy(proposed)
        # Discard an edit where it erases contrast or reverses the detail.
        trust = (1-energy(old-proposed)/(ref+.00005)).clamp(0, 1)
        gain = ((ref+.00005)/(value+.00005)).sqrt().clamp(1., 1.35)
        mix = trust*((value+.00005)/(ref+.00005)).clamp_max(1.)
        return old+expand(mix, old.shape[-2:])*(proposed*expand(gain, old.shape[-2:])-old)

    def forward(self, x):
        s, out = self.restore(x)
        size = s.shape[-2:]
        pair = torch.cat([s, out], 1)
        dc = pair.mean((2, 3), keepdim=True)
        middle, low = [expand(mean(pair, k), size) for k in (4, 16)]
        result = dc[:, :3]
        for band, k in ((pair-middle, 16), (middle-low, 32), (low-dc, max(size))):
            a, b = band.chunk(2, 1)
            result = result+self.constrain(a, b, k)
        return result+(s-result).mean((2, 3), keepdim=True)


class PreserveRGB(Preserve):
    parent = PaletteRGB.parent


class Texture(Preserve):
    """Boost shared luminance edges, suppressing weak or inconsistent texture."""
    def forward(self, x):
        y = super().forward(x)
        def luma(z):
            return .299*z[:, :1]+.587*z[:, 1:2]+.114*z[:, 2:3]
        def smooth(v, k):
            return F.avg_pool2d(v, k, 1, k//2, count_include_pad=False)
        pair = torch.cat([luma(x), luma(y)], 1)
        a, b = (pair-smooth(pair, 3)).chunk(2, 1)
        aa, bb, ab = smooth(torch.cat([a*a, b*b, a*b], 1), 5).chunk(3, 1)
        agreement = (ab/((aa+.000025)*(bb+.00005)).sqrt()).clamp(0, 1)
        # Avoid a second large amplification on already strong edges.
        detail = .22*agreement*b/(1+bb/.005)
        return y+detail-detail.mean((2, 3), keepdim=True)


class TextureRGB(Texture):
    parent = PaletteRGB.parent


class TextureViews(Texture):
    """Average aligned flip predictions to suppress orientation-dependent artifacts."""
    def forward(self, x):
        y = super().forward(x)
        for dims in [(-1,), (-2,), (-1, -2)]:
            y = y+super().forward(x.flip(dims)).flip(dims)
        return .25*y


SPATIAL = {'spatial_rank': SpatialPalette, 'spatial_rgb': SpatialRGB}
PRESERVE = {'preserve_rank': Preserve, 'preserve_rgb': PreserveRGB,
            'texture_rank': Texture, 'texture_rgb': TextureRGB, 'texture_views': TextureViews}
SOURCES = {'spatial_rank': 'palette_rank', 'spatial_rgb': 'palette_rgb'}


@torch.no_grad()
def prepare(root, mode):
    source = SOURCES[mode]
    state = load(root/source/'best.pt')
    model = SPATIAL[mode]().eval().to(memory_format=torch.channels_last)
    missing, extra = model.load_state_dict(state['net'], strict=False)
    if extra or any(not k.startswith('spatial.') for k in missing):
        raise ValueError('Incompatible palette checkpoint')
    for split in ('train', 'val'):
        path = root/(split+'_'+mode+'.pt')
        if path.exists():
            continue
        f = load(root/(split+'_palette.pt'))[0]
        if mode == 'spatial_rgb':
            enc = load(root/(split+'_colour.pt'))
            bands = load(root/(split+'_bands.pt'))
            if enc['step'] != bands['step'] or enc['step'] != load(root/'student/best.pt')['step']:
                raise ValueError('Stale RGB cache')
            x = enc['features'][:, :3]/3+.5
            base = enc['base']
            y = base+enc['residual']
            stats = bands['stats']
        else:
            rows = []
            for i, batch in enumerate(load(root/(split+'.pt'))['images'].split(2)):
                x, y = batch.float().div_(255).unbind(1)
                base = model.base(x).clamp(0, 1)
                rows.append((mean(x, 16), mean(base, 16), mean(y, 16), moments(x, base, y)))
                if i % 64 == 0:
                    print('encode', split, 2*i+len(x), len(f), flush=True)
            x, base, y, stats = [torch.cat(c) for c in zip(*rows)]
        mu = base.mean((2, 3))
        std = (base.var((2, 3), unbiased=False)+stats[:, :, 0].sum(1).mean((2, 3))).sqrt()
        s, g = calibrate(model.palette, f, mu, std, base)
        g = g[:, None, :, None, None]
        stats[:, :, 0] *= g*g
        stats[:, :, 2] *= g
        stats[:, :, 3] *= g
        feat = torch.cat([inputs(a, b, c, d[:, :, :3]) for a, b, c, d in
                          zip(f.split(64), x.split(64), s.split(64), stats.split(64))])
        save(dict(data=(feat, s, y, stats), parent=state['step']), path)
        print('saved', path, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain')
    parser.add_argument('mode', choices=list(SPATIAL))
    args = parser.parse_args()
    root = ROOT/args.domain
    setup()
    torch.set_num_threads(2)
    with open(root/(args.mode+'.lock'), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(root, args.mode)
