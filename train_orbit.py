"""Calibrate the three local edit components on held-out paired windows."""
import sys
import fcntl
import time
import torch

from fit import load, measure, setup, write, SEED
from pairs import ROOT, save
from orbit_refine import OrbitRefine
from paired_refine import errors


@torch.inference_mode()
def choose(net, data):
    levels = torch.tensor([0., .20, .35, .55, .75, 1., 1.2, 1.4])
    parent = net.amount.expand(1, 3)
    # The equal-weight case reproduces the selected native correction.
    choices = torch.cat([parent, torch.cartesian_prod(levels, levels, levels)])
    totals = torch.zeros(len(choices), 2, dtype=torch.double)
    for a, y, scene in zip(*(v.split(256) for v in data)):
        x = a.float()
        base, target = x[:, 3:, 5:10, 5:10], y.float()/255
        lum, colour, offset = net.parts_orbit(x, scene)
        terms = torch.stack([lum.expand_as(base), colour, offset]).flatten(1)
        for start in range(0, len(choices), 48):
            w = choices[start:start+48]
            z = (w @ terms).view(len(w), *base.shape)+base
            e, s = errors(z.clamp(0, 1).flatten(0, 1), target.repeat(len(w), 1, 1, 1))
            totals[start:start+len(w)] += torch.stack([e,s], 1).view(len(w), -1, 2).double().sum(1)
    e, s = (totals/len(data[0])).T
    utility = s-2*e
    k = int(utility.argmax())
    net.mixing.copy_(choices[k])
    def row(j):
        return dict(weights=choices[j].tolist(), mse=float(65025*e[j]), ssim=float(s[j]),
                    score=float(utility[j]))
    return dict(parent=row(0), selected=row(k), n=len(data[0]))


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'orbit_refine'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    net = OrbitRefine().eval().to(memory_format=torch.channels_last)
    if (out/'best.pt').exists():
        ck = load(out/'best.pt')
        net.load_state_dict(ck['net'])
    else:
        ck = load(root/'paired_refine/best.pt')
        net.load_state_dict(dict(ck['net'], mixing=net.mixing))
        summary = choose(net, load(root/'paired_refine/val_windows.pt'))
        write(dict(parent='paired_refine', parent_step=ck['step'], seed=SEED,
                   domain=root.name), out/'config.json')
        write(summary, out/'validation.json')
        print(root.name, 'validation', summary, flush=True)
        save(dict(step=ck['step'], net=net.state_dict()), out/'best.pt')
    write(dict(step=ck['step'], steps=ck['step'], device='cpu', source='paired_refine'),
          out/'progress.json')
    test = dict(step=ck['step'], **measure(net, load(root/'test.pt')['images']))
    write(test, out/'test.json')
    print(root.name, 'test', test, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_orbit.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = sys.argv[1:]
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if (ROOT/domain/'paired_refine/test.json').exists():
                    run(ROOT/domain)
                    pending.remove(domain)
                    break
            else:
                time.sleep(30)
