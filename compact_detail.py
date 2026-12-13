"""Distill the global palette and spatial modulation into one shared descriptor head."""
import math
import sys
import fcntl
import torch
from torch import nn

from fit import load, measure, setup, write, SEED
from pairs import ROOT, save
from pyramid_detail import PyramidDetail

STEPS = 4800


class CompactDetail(PyramidDetail):
    def __init__(self):
        super().__init__()
        # The two original MLPs are absent from the deployed model.
        del self.palette.layers
        del self.scene
        self.shared = nn.Sequential(nn.Linear(138, 88), nn.SiLU(), nn.Linear(88, 102))

    def conditioning(self, descriptor):
        v = ((descriptor-self.palette.center)/self.palette.scale).clamp(-4, 4)
        mu, std, code = self.shared(v).split((3, 3, 96), 1)
        return (.43+.1*mu, .19+.06*std), code


def distill(root, factor=False):
    setup()
    torch.set_num_threads(2)
    out = root/('factor_detail' if factor else 'compact_detail')
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    parent = load(root/'pyramid_detail/best.pt')
    teacher = PyramidDetail().eval().requires_grad_(False)
    teacher.load_state_dict(parent['net'])
    if factor:
        from factor_detail import FactorDetail
        net = FactorDetail().eval()
    else:
        net = CompactDetail().eval()
    state = {k:v for k,v in parent['net'].items() if not k.startswith(('scene.', 'palette.layers.'))}
    net.load_state_dict(dict(net.state_dict(), **state))
    head = net.shared
    def encode(split):
        f = load(root/(split+'_palette.pt'))[0]
        return ((f-teacher.palette.center)/teacher.palette.scale).clamp(-4, 4)
    def target(v):
        return torch.cat([teacher.palette.layers(v), teacher.scene(v)], 1)
    x, val = encode('train'), encode('val')
    train_y, val_y = target(x), target(val)
    scale = train_y.std(0).clamp_min(.02)
    def loss(p, y):
        errors = ((p-y)/scale).square()
        return .4*errors[:, :6].mean()+.6*errors[:, 6:].mean()
    opt = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.001)
    first, best = 0, math.inf
    if (out/'last.pt').exists():
        ck = load(out/'last.pt')
        head.load_state_dict(ck['head'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['rng'])
        first, best = ck['step'], ck['best']
    elif factor:
        head.initialize(teacher, x)
        with torch.no_grad():
            best = float(loss(head(val), val_y))
        save(dict(net=net.state_dict(), step=0), out/'best.pt')
        write(dict(step=0, normalized_error=best), out/'validation.json')
    else:
        # Initialize with the most active features of the teacher's scene path.
        with torch.no_grad():
            importance = teacher.scene[1](teacher.scene[0](x)).std(0)*teacher.scene[2].weight.norm(dim=0)
            idx = importance.topk(88).indices
            head[0].weight.copy_(teacher.scene[0].weight[idx])
            head[0].bias.copy_(teacher.scene[0].bias[idx])
            head[2].weight[6:].copy_(teacher.scene[2].weight[:, idx])
            head[2].bias[6:].copy_(teacher.scene[2].bias)
    write(dict(seed=SEED, domain=root.name, parent='pyramid_detail', parent_step=parent['step'],
               steps=STEPS), out/'config.json')
    for step in range(first+1, STEPS+1):
        # Use training descriptors plus interpolated water conditions. Evaluate
        # the nonlinear teacher at the interpolated point, not its endpoints.
        a, b = x[torch.randint(len(x), (2, 96))]
        mix = (torch.rand(96, 1)-.5).clamp_min(0)
        u = torch.lerp(a, b, mix)
        opt.param_groups[0]['lr'] = (.0002 if factor else .002)*(.51+.49*math.cos(math.pi*step/STEPS))
        opt.zero_grad(set_to_none=True)
        err = loss(head(u), target(u))
        err.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        if step % 200 == 0:
            with torch.no_grad():
                score = float(loss(head(val), val_y))
            if score < best:
                best = score
                save(dict(net=net.state_dict(), step=step), out/'best.pt')
                write(dict(step=step, normalized_error=best), out/'validation.json')
            save(dict(step=step, best=best, head=head.state_dict(), opt=opt.state_dict(),
                      rng=torch.get_rng_state()), out/'last.pt')
            row = dict(steps=STEPS, step=step, device='cpu', score=score, best=best)
            write(row, out/'progress.json')
            if step % 1200 == 0:
                print(root.name, row, flush=True)
            if (ROOT/'STOP').exists():
                return
    ck = load(out/'best.pt')
    net.load_state_dict(ck['net'])
    net.to(memory_format=torch.channels_last)
    scores = measure(net, load(root/'test.pt')['images'])
    write(dict(step=ck['step'], **scores), out/'test.json')
    print(root.name, 'test', scores, flush=True)


if __name__ == '__main__':
    factor = '--factor' in sys.argv
    for name in (s for s in sys.argv[1:] if s != '--factor'):
        if (ROOT/'STOP').exists():
            break
        lockfile = 'factor_detail.lock' if factor else 'compact_detail.lock'
        with open(ROOT/name/lockfile, 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            distill(ROOT/name, factor)
