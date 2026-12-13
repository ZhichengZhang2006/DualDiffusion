"""Fit the exposure profile once per domain and evaluate on all held-out images."""
import fcntl
import sys
import time

import torch
from contrast_profile import ContrastProfile
from fit import load, setup, write, measure, SEED
from pairs import ROOT, save


def run(root, gate=False, preference=False, order=False):
    setup()
    torch.set_num_threads(2)
    mode = 'clip_preference' if preference else 'profile_gate' if gate else 'contrast_profile'
    out = root/('water_order' if order else mode)
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    if order:
        from water_order import WaterOrder
        net = WaterOrder()
    elif preference:
        from clip_preference import Preference
        net = Preference()
    elif gate:
        from profile_gate import ProfileGate
        net = ProfileGate()
    else:
        net = ContrastProfile()
    net.eval().to(memory_format=torch.channels_last)
    source = 'contrast_profile' if gate or preference else 'paired_refine'
    parent = load(root/source/'best.pt')
    net.load_state_dict(dict(net.state_dict(), **parent['net']))
    if (out/'best.pt').exists():
        net.load_state_dict(load(out/'best.pt')['net'])
    else:
        if order:
            summary = net.learn(root)
        elif preference:
            summary = net.fit_preference(root)
        elif gate:
            summary = net.calibrate_profile(root)
        else:
            summary = net.learn(load(root/'train.pt'))
        write(dict(parent=source, parent_step=parent['step'],
                   seed=SEED, **summary), out/'config.json')
        print(root.name, 'reference', summary, flush=True)
        write(dict(steps=summary['n'], step=summary['n'], device='cpu'), out/'progress.json')
        save(dict(net=net.state_dict(), step=parent['step']), out/'best.pt')
    scores = dict(step=parent['step'], **measure(net, load(root/'test.pt')['images']))
    write(scores, out/'test.json')
    print(root.name, 'test', scores, flush=True)


if __name__ == '__main__':
    gate = '--gate' in sys.argv
    preference = '--preference' in sys.argv
    order = '--order' in sys.argv
    if sum((gate, preference, order)) > 1:
        raise SystemExit('Select one profile control per run')
    name = 'order' if order else 'preference' if preference else 'gate' if gate else 'profile'
    with open(ROOT/f'train_{name}.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = [d for d in sys.argv[1:] if d not in ('--gate', '--preference', '--order')]
        source = 'contrast_profile' if gate or preference else 'paired_refine'
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if (ROOT/domain/source/'test.json').exists():
                    run(ROOT/domain, gate, preference, order)
                    pending.remove(domain)
                    break
            else:
                time.sleep(30)
