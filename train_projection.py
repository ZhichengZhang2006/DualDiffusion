"""Fit and validate an eight-direction tone update on matched pyramid outputs."""
import fcntl
import sys
import time

import torch

from fit import load, setup, write, measure, SEED
from pairs import ROOT, save
from render_pairs import CHUNK
from tone_projection import ToneProjection, moments, measures, WIDTH

STEPS = 1000


@torch.no_grad()
def collect(root, split, model):
    dest = root/'tone_projection'
    source = root/'pyramid_pairs'/split
    images = load(root/(split+'.pt'))['images']
    rows = []
    for start in range(0, len(images), CHUNK):
        if (ROOT/'STOP').exists():
            return
        path = dest/f'{split}_{start:06}.pt'
        if path.exists():
            rows.append(load(path))
            continue
        enhanced = load(source/f'{start:06}.pt')
        batch = []
        for pair, pred in zip(images[start:start+CHUNK].split(4), enhanced.split(4)):
            x, y = pair.float().div_(255).unbind(1)
            batch.append(moments(model, x, pred.float(), y))
        blocks = tuple(torch.cat(group) for group in zip(*batch))
        save(blocks, path)
        rows.append(blocks)
        print(root.name, split, start+len(enhanced), 'of', len(images), flush=True)
    return tuple(torch.cat(group).double() for group in zip(*rows))


def optimize(train, val):
    # Solve a range of trade-offs together. The zero candidate always meets
    # the validation budget, so no edit is mandatory.
    levels = torch.tensor([0., .02, .05, .10, .20, .40, .8, 1.6, 3.2], dtype=torch.double)
    var = torch.zeros(len(levels), WIDTH, requires_grad=True, dtype=torch.double)
    opt = torch.optim.Adam([var], lr=.03)
    for i in range(STEPS):
        opt.zero_grad(set_to_none=True)
        dp, dm, ds, benefit = measures(var, train).T
        cost = -dp+.004*dm+22*ds+.026*var.square().sum(1)
        (cost-levels*benefit).sum().backward()
        opt.step()
        with torch.no_grad():
            var.clamp_(-.65, 1.)
    path = torch.cat([torch.zeros_like(var[:1]), var.detach()])
    m = measures(path, val)
    dp, dm, ds, utility = m.T
    # Rank feasible candidates using the same fixed rule on every domain.
    ok = (dp >= -.035) & (dm <= 2.5) & (ds <= .00085)
    choice = int((utility+.5*dp-10*ds).masked_fill(~ok, -torch.inf).argmax())
    rows = [dict(weights=w.tolist(), delta_psnr=float(a), delta_mse=float(b),
                 delta_structure_cost=float(c), alignment=float(d), eligible=bool(g))
            for w, (a, b, c, d), g in zip(path, m, ok)]
    return path[choice], dict(index=choice, selected=rows[choice], candidates=rows)


def main(root):
    setup()
    torch.set_num_threads(2)
    out = root/'tone_projection'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    ck = load(root/'pyramid_detail/best.pt')
    net = ToneProjection().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(dict(ck['net'], coeff=net.coeff))
    write(dict(parent='pyramid_detail', parent_step=ck['step'], steps=STEPS,
               domain=root.name, seed=SEED), out/'config.json')
    if (out/'best.pt').exists():
        net.load_state_dict(load(out/'best.pt')['net'])
    else:
        data = []
        for split in ('train', 'val'):
            data.append(collect(root, split, net))
            if (ROOT/'STOP').exists():
                return
        weights, summary = optimize(*data)
        net.coeff.copy_(weights)
        write(summary, out/'validation.json')
        print(root.name, 'validation before clipping', summary['selected'], flush=True)
        save(dict(net=net.state_dict(), step=STEPS), out/'best.pt')
    write(dict(steps=STEPS, step=STEPS, device='cpu'), out/'progress.json')
    row = dict(step=STEPS, **measure(net, load(root/'test.pt')['images']))
    write(row, out/'test.json')
    print(root.name, 'test', row, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_projection.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(sys.argv[1:])
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if (ROOT/domain/'pyramid_pairs/val/complete.json').exists():
                    main(ROOT/domain)
                    pending.remove(domain)
                    break
            else:
                time.sleep(20)
