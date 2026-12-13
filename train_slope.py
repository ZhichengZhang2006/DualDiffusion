"""Distill changes of global controls between semantically related training pairs."""
import fcntl
import math
import sys

from queue_jobs import DOMAINS, ROOT
from train_prism import queue


def distill(root, net, out):
    import torch
    from torch import nn
    from bounded_path import BoundedPath
    from fit import load, write
    from pairs import save
    from train_lean import inputs

    teacher = BoundedPath().eval().requires_grad_(False)
    teacher.load_state_dict(load(root/'bounded_path/best.pt')['net'])
    data = inputs(root, 'train', teacher)
    val = inputs(root, 'val', teacher)
    if data is None or val is None:
        return False
    teacher.cuda()
    heads = nn.ModuleList([net.base.rgb.context, net.shared])
    x, d = (t.cuda() for t in data)
    xv, dv = (t.cuda() for t in val)
    raw = torch.load(str(root/'train.pt'), map_location='cpu', mmap=True)
    clear = nn.functional.normalize(raw['clip'][:, 1].float().cuda(), dim=1)
    # Use the clear reference for semantic neighbourhoods so that shared
    # water colour is less likely to dominate the choice of neighbours.
    sim = clear @ clear.T
    sim.fill_diagonal_(-torch.inf)
    neighbours = sim.topk(8, dim=1).indices
    del sim

    def target(a, b):
        return torch.cat([teacher.base.rgb.context(a), teacher.palette.layers(b), teacher.scene(b)], 1)

    def student(a, b):
        return torch.cat([heads[0](a), heads[1](b)], 1)

    truth = target(x, d)
    valid = target(xv, dv)
    scale = truth.std(0).clamp_min(.02)
    weight = torch.cat([scale.new_full((n,), v/n) for n, v in
                        [(80,.08), (80,.08), (12,.29), (6,.38), (96,.17)]])

    def error(diff):
        return ((diff/scale).square() @ weight).mean()

    opt = torch.optim.AdamW(heads.parameters(), lr=.00015, weight_decay=.0002)
    first, steps = 0, 2000
    if (out/'last.pt').exists():
        last = load(out/'last.pt')
        heads.load_state_dict(last['heads'])
        opt.load_state_dict(last['opt'])
        torch.cuda.set_rng_state(last['gpu'])
        first, best = last['step'], last['best']
    else:
        with torch.no_grad():
            best = float(error(student(xv, dv)-valid))
        save(dict(heads=heads.state_dict(), step=0, error=best), out/'chosen.pt')
        print(root.name, 'initial control error', best, flush=True)
    for step in range(first+1, steps+1):
        a = torch.randint(len(x), (128,), device=x.device)
        b = neighbours[a, torch.randint(8, a.shape, device=x.device)]
        # Compare secants around an interior point in the control inputs.
        t = torch.rand(len(a), 1, device=x.device)*.7+.15
        def points(z):
            return torch.cat([z[a], z[b], torch.lerp(z[a], z[b], t-.1),
                              torch.lerp(z[a], z[b], t+.1)])
        u, v = points(x), points(d)
        residual = student(u, v)-target(u, v)
        r1, r2, left, right = residual.chunk(4)
        slope = error(5*(right-left))
        loss = error(residual)+.35*slope+.15*error(r2-r1)
        opt.param_groups[0]['lr'] = .00015*(.53+.47*math.cos(math.pi*step/steps))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(heads.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step%250 == 0 or (ROOT/'STOP').exists():
            with torch.no_grad():
                score = float(error(student(xv, dv)-valid))
            if score < best:
                best = score
                save(dict(heads=heads.state_dict(), step=step, error=best), out/'chosen.pt')
            save(dict(heads=heads.state_dict(), step=step, best=best, opt=opt.state_dict(),
                      gpu=torch.cuda.get_rng_state()), out/'last.pt')
            row = dict(step=step, steps=steps, device='cuda', val_error=score,
                       slope_error=float(slope.detach()), best=best)
            print(root.name, row, flush=True)
            write(row, out/'progress.json')
            if (ROOT/'STOP').exists():
                return False
    heads.load_state_dict(load(out/'chosen.pt')['heads'])
    return True


def train(domain):
    import torch
    from fit import load, write, measure_final, setup, SEED
    from image_features import shared_features
    from pairs import save
    from slope_path import SlopePath
    from train_current import select
    from train_gradient import moments

    root = ROOT/domain
    out = root/'slope_path'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    setup()
    net = SlopePath().eval()
    if not (out/'best.pt').exists():
        parent = load(root/'lean_path/best.pt')
        keep = {k:v for k,v in parent['net'].items() if not k.startswith('level.')}
        net.load_state_dict(dict(net.state_dict(), **keep))
        info = dict(seed=SEED, domain=domain, parent='lean_path', parent_step=parent['step'],
                    teacher='bounded_path', neighbours=8, **net.learn_prior(root), **net.learn_clarity(root))
        write(info, out/'config.json')
        val = load(root/'scene_fit/val.pt')
        with torch.no_grad():
            levels = torch.cat([net.severity(a,b) for a,b in
                                zip(val['desc'].split(64), val['patches'].split(64))])
        if not distill(root, net.cuda(), out):
            return
        chosen = load(out/'chosen.pt')
        def directions(x):
            with shared_features():
                return net.fields(x)
        stats = moments(root, directions, out, 'cuda')
        if stats is None:
            return
        net.cpu()
        row = select(net, stats, levels)
        write(dict(step=chosen['step'], control_error=chosen['error'], **row), out/'validation.json')
        save(dict(net=net.state_dict(), step=chosen['step']), out/'best.pt')
        print(domain, 'selected', chosen['step'], row, flush=True)
    ck = load(out/'best.pt')
    net.load_state_dict(ck['net'])
    result = measure_final(net.cuda(), load(root/'test.pt')['images'], out, ck['step'])
    write(result, out/'test.json')
    print(domain, 'test', result, flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 1:
        with open(ROOT/'slope_queue.lock', 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            queue('slope', 'prism')
    elif len(sys.argv) == 2 and sys.argv[1] in DOMAINS:
        train(sys.argv[1])
    else:
        raise SystemExit('Use train_slope.py to queue all domains or supply one domain')
