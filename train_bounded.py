"""Fit a shared validation budget for all images within each training domain."""
import fcntl
import sys
import time

import torch

from bounded_path import BoundedPath, calibrate
from fit import load, setup, write, measure, SEED
from pairs import ROOT, save


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'bounded_path'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    model = BoundedPath().eval().to(memory_format=torch.channels_last)
    if not (out/'best.pt').exists():
        parent = load(root/'trajectory_patch/best.pt')
        ordinal = load(root/'water_order/best.pt')['net']
        # Only the training-pair order estimator is transferred. The patch
        # branch and all diffusion parameters come from trajectory_patch.
        state = dict(model.state_dict(), **parent['net'])
        for key in ('level.weight','level_mean','level_std','interval'):
            state[key] = ordinal[key]
        model.load_state_dict(state)
        summary = calibrate(model, load(root/'val.pt')['images'])
        write(dict(seed=SEED, domain=root.name, parent='trajectory_patch',
                   parent_step=parent['step'], order='water_order'), out/'config.json')
        write(summary, out/'validation.json')
        n = summary['validation_pairs']
        write(dict(steps=n, step=n, device='cpu'), out/'progress.json')
        save(dict(net=model.state_dict(), step=parent['step']), out/'best.pt')
        print(root.name, 'validation', summary, flush=True)
    ck = load(out/'best.pt')
    model.load_state_dict(ck['net'])
    scores = dict(step=ck['step'], **measure(model, load(root/'test.pt')['images']))
    write(scores, out/'test.json')
    print(root.name, 'test', scores, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_bounded.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(sys.argv[1:])
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if all((ROOT/domain/m/'test.json').exists() for m in ('water_order','trajectory_patch')):
                    run(ROOT/domain)
                    pending.remove(domain)
                    break
            else:
                time.sleep(30)
