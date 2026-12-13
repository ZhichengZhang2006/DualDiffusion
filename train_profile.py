"""Fit the exposure profile once per domain and evaluate on all held-out images."""
import fcntl
import sys
import time

import torch
from contrast_profile import ContrastProfile
from fit import load, setup, write, measure, SEED
from pairs import ROOT, save


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'contrast_profile'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    net = ContrastProfile().eval().to(memory_format=torch.channels_last)
    parent = load(root/'paired_refine/best.pt')
    net.load_state_dict(dict(parent['net'], reference=net.reference))
    if (out/'best.pt').exists():
        net.load_state_dict(load(out/'best.pt')['net'])
    else:
        summary = net.learn(load(root/'train.pt'))
        write(dict(parent='paired_refine', parent_step=parent['step'],
                   seed=SEED, **summary), out/'config.json')
        print(root.name, 'reference', summary, flush=True)
        write(dict(steps=summary['n'], step=summary['n'], device='cpu'), out/'progress.json')
        save(dict(net=net.state_dict(), step=parent['step']), out/'best.pt')
    scores = dict(step=parent['step'], **measure(net, load(root/'test.pt')['images']))
    write(scores, out/'test.json')
    print(root.name, 'test', scores, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_profile.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(sys.argv[1:])
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if (ROOT/domain/'paired_refine/test.json').exists():
                    run(ROOT/domain)
                    pending.remove(domain)
                    break
            else:
                time.sleep(30)
