"""Supervise image-specific colour curves with reference quantiles and CLIP margins."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from field_clip import margins
from palette import LEVELS, describe
from scale_clip import AdaptiveAnchor

PROBS = LEVELS[2:-2]


def quantiles(x):
    bins = (x.flatten(2)*255).round().clamp(0, 255).long()
    hist = x.new_zeros(len(x), 3, 256)
    hist.scatter_add_(2, bins, torch.ones_like(bins, dtype=x.dtype))
    cdf = hist.cumsum(-1)/bins.size(-1)
    return torch.searchsorted(cdf, x.new_tensor(PROBS).expand(len(x), 3, -1).contiguous()).float()/255


class Curve(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center', torch.zeros(138))
        self.register_buffer('spread', torch.ones(138))
        self.register_buffer('prior', torch.zeros(1, 3, len(PROBS)))
        self.register_buffer('identity', torch.eye(3))
        self.encode = nn.Sequential(nn.Linear(46, 18), nn.SiLU(), nn.Dropout(.08))
        self.margin = nn.Linear(54, 3)
        self.decode = nn.Sequential(nn.Linear(60, 16), nn.SiLU(), nn.Linear(16, len(PROBS)))

    def forward(self, f):
        z = ((f-self.center)/self.spread).clamp(-4, 4)
        h = self.encode(z.view(-1, 3, 46))
        change = self.margin(h.flatten(1))
        ordered = torch.cat([h, h.roll(-1, 1), h.roll(1, 1)], 2)
        decoded = self.decode(torch.cat([ordered, self.identity.expand(len(h), -1, -1),
                                          change[:, None].expand(-1, 3, -1)], 2))
        return self.prior+.1*decoded, change


def corrections(base, estimated):
    # Build the mapping on the intensity axis. Regularize duplicate knots
    # towards the identity and bound the local change of slope.
    source = quantiles(base)
    dest = estimated.clamp(0, 1).sort(2).values
    axis = base.new_tensor(PROBS).view(1, 1, -1)
    knots = .95*source+.05*axis
    delta = (dest-source).clamp(-.12, .12)
    grid = torch.linspace(0, 1, 256, device=base.device).expand(len(base), 3, -1).contiguous()
    idx = torch.searchsorted(knots, grid).clamp(1, len(PROBS)-1)
    left = knots.gather(2, idx-1)
    span = knots.gather(2, idx)-left
    lo = delta.gather(2, idx-1)
    alpha = ((grid-left)/span).clamp(0, 1)
    lut = lo+alpha*(delta.gather(2, idx)-lo)
    inc = lut.diff(dim=2).clamp(-.65/255, .65/255)
    limited = F.pad(inc.cumsum(2), (1, 0))
    lut = limited+(lut-limited).mean(2, keepdim=True)
    pos = base.flatten(2)*255
    k = pos.long().clamp(0, 254)
    edit = torch.lerp(lut.gather(2, k), lut.gather(2, k+1), pos-k).view_as(base)
    dc = edit.mean((2, 3), keepdim=True)
    return dc, edit-dc


class TransportClip(AdaptiveAnchor):
    def __init__(self):
        super().__init__()
        self.curve = Curve()
        self.register_buffer('mix', torch.zeros(2))

    def parts(self, x):
        base = super().forward(x).clamp(0, 1)
        q, _ = self.curve(describe(x))
        return base, *corrections(base, q)

    def forward(self, x):
        base, dc, shape = self.parts(x)
        return base+self.mix[0]*dc+self.mix[1]*shape


def fit_curve(root):
    from fit import load, setup, write
    from pairs import save
    setup()
    torch.set_num_threads(2)
    out = root/'transport_fit'
    out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():
        return
    data = {}
    for split in ('train', 'val'):
        f = load(root/(split+'_palette.pt'))[0]
        pairs = load(root/(split+'.pt'))
        if split == 'train':
            changes = margins(pairs['clip'].float(), pairs['text'].float())
        q = torch.cat([quantiles(b[:, 1].float()/255) for b in pairs['images'].split(16)])
        data[split] = f, q
        del pairs
    f, q = data['train']
    vf, vq = data['val']
    model = Curve()
    model.center.copy_(f.mean(0))
    model.spread.copy_(f.std(0).clamp_min(.005))
    model.prior.copy_(q.mean(0, keepdim=True))
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    start, best, steps = 0, math.inf, 4800
    if (out/'last.pt').exists():
        state = load(out/'last.pt')
        model.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
        torch.set_rng_state(state['rng'])
        start, best = state['step'], state['score']
    def objective(a, b):
        e = (a-b).square().mean((1, 2))/.005
        return (e+.65*(e+.06).log()).mean()
    for i in range(start+1, steps+1):
        j = torch.randint(len(f), (64,))
        opt.param_groups[0]['lr'] = .003*(.55+.45*math.cos(math.pi*i/steps))
        pred, semantic = model.train()(f[j])
        order = F.relu(-pred.diff(dim=2)).mean()
        loss = objective(pred, q[j])+.15*F.smooth_l1_loss(semantic, changes[j])+4*order
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        if i % 100 == 0:
            with torch.no_grad():
                val = model.eval()(vf)[0].sort(2).values
                score = float(objective(val, vq))
            if score < best:
                best = score
                save(dict(net=model.state_dict(), step=i, score=score), out/'best.pt')
            save(dict(net=model.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state(),
                      step=i, score=best), out/'last.pt')
            write(dict(step=i, steps=steps, score=score, best=best), out/'progress.json')
    state = load(out/'best.pt')
    record = dict(step=state['step'], steps=steps, score=best, device='cpu')
    write(record, out/'complete.json')
    print(root.name, 'transport_fit', record, flush=True)
