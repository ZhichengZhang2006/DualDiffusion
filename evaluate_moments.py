"""Independent evaluation of matched six-dimensional residual diffusion arms."""
import argparse
import fcntl
import json
import subprocess
import sys
import time

import torch

from fit import load, measure, setup, write
from moment_diffusion import MODES, MomentStudent
from pairs import ROOT, save
from train_palette import select


def evaluate(root):
    parent = load(root/'joint/best.pt')
    shared = []
    for mode in MODES:
        out = root/mode
        out.mkdir(exist_ok=True)
        if (out/'test.json').exists():
            continue
        fit = root/(mode+'_fit')
        cfg = json.loads((fit/'complete.json').read_text())
        state = load(fit/'best.pt')
        model = MomentStudent().eval().to(memory_format=torch.channels_last)
        model.base.load_state_dict(parent['net'])
        model.palette.load_state_dict(state['net'])
        # Both arms see precisely the same frozen base and validation images.
        validation = select(model, root, shared)
        write(validation, out/'validation.json')
        write(dict(cfg, parent='joint', parent_step=parent['step']), out/'config.json')
        print(root.name, mode, validation, flush=True)
        if validation['selected'] == validation['original']:
            write(validation, out/'inactive.json')
            continue
        save(dict(step=state['step'], net=model.state_dict()), out/'best.pt')
        write(json.loads((fit/'progress.json').read_text()), out/'progress.json')
        result = dict(step=state['step'], **measure(model, load(root/'test.pt')['images']))
        write(result, out/'test.json')
        print(root.name, mode, 'test', result, flush=True)
    ready = [m for m in MODES if (root/m/'test.json').exists()]
    if root.name == 'UIEB':
        for m in ready:
            subprocess.run([sys.executable, '-u', 'efficiency.py', m], check=True)
    if ready and root.name != 'UFO':
        subprocess.run([sys.executable, '-u', 'quality.py', *ready], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domains', nargs='+')
    args = parser.parse_args()
    setup()
    torch.set_num_threads(2)
    with open(ROOT/'evaluate_moments.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for d in args.domains:
            root = ROOT/d
            while not (ROOT/'STOP').exists():
                if (root/'joint/test.json').exists() and all(
                        (root/(m+'_fit')/'complete.json').exists() for m in MODES):
                    evaluate(root)
                    break
                time.sleep(30)
        print('Finished requested moment evaluations', flush=True)
