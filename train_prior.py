"""Fit the diffusion path prior as each domain finishes full-frame training."""
import fcntl
import sys
import time

import torch
from fit import SEED, load, measure, setup, write
from flow_prior import FlowPrior
from pairs import ROOT, save
from train_gradient import fit


def train(root):
    setup()
    torch.set_num_threads(2)
    out = root/'flow_prior'
    out.mkdir(exist_ok=True)
    model = FlowPrior().eval().to(memory_format=torch.channels_last)
    if not (out/'best.pt').exists():
        parent = load(root/'reflow_path/best.pt')
        model.load_state_dict(dict(model.state_dict(), **parent['net']))
        info = dict(seed=SEED, parent='reflow_path', parent_step=parent['step'],
                    domain=root.name, **model.learn_prior(root), **model.learn_gradients(root))
        write(info, out/'config.json')
        print(root.name, 'prior', info, flush=True)
        stats = fit(root, model, out, joint=True)
        if stats is None:
            return
        write(stats, out/'validation.json')
        save(dict(net=model.state_dict(), step=stats['n']), out/'best.pt')
        print(root.name, 'selected', stats, flush=True)
    chosen = load(out/'best.pt')
    model.load_state_dict(chosen['net'])
    row = dict(step=chosen['step'], **measure(model, load(root/'test.pt')['images']))
    write(row, out/'test.json')
    print(root.name, 'test', row, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_prior.lock', 'a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = [ROOT/d for d in sys.argv[1:] if not (ROOT/d/'flow_prior/test.json').exists()]
        while pending and not (ROOT/'STOP').exists():
            for root in pending.copy():
                if (ROOT/'STOP').exists():
                    break
                if (root/'reflow_path/test.json').exists():
                    train(root)
                    pending.remove(root)
            if pending:
                time.sleep(30)
