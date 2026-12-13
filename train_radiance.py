"""Estimate exposure-conditioned distributions and calibrate on paired validation."""
import fcntl
import sys
import time

import torch
from bounded_path import calibrate
from fit import SEED, setup, load, measure, write
from pairs import ROOT, save
from radiance_path import RadiancePath


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'radiance_path'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    model = RadiancePath().eval().to(memory_format=torch.channels_last)
    if not (out/'best.pt').exists():
        parent = load(root/'lean_path/best.pt')
        model.load_state_dict(dict(model.state_dict(), **parent['net']))
        selection = model.learn(root)
        write(dict(domain=root.name, seed=SEED, parent='lean_path',
                   parent_step=parent['step'], selection=selection), out/'config.json')
        print(root.name, 'reference', selection, flush=True)
        stats = calibrate(model, load(root/'val.pt')['images'])
        write(stats, out/'validation.json')
        n = stats['validation_pairs']
        write(dict(steps=n, step=n, device='cpu'), out/'progress.json')
        save(dict(net=model.state_dict(), step=parent['step']), out/'best.pt')
        print(root.name, 'validation', stats, flush=True)
    best = load(out/'best.pt')
    model.load_state_dict(best['net'])
    row = dict(step=best['step'], **measure(model, load(root/'test.pt')['images']))
    write(row, out/'test.json')
    print(root.name, 'test', row, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_radiance.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(sys.argv[1:])
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if (ROOT/domain/'lean_path/test.json').exists():
                    run(ROOT/domain)
                    pending.remove(domain)
                    break
            else:
                time.sleep(30)
