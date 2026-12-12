"""Independent evaluation of contrast-preserving spatial corrections."""
import argparse
import fcntl
import subprocess
import sys
import torch
from fit import load, measure, setup, write
from pairs import ROOT, save
from spatial_palette import PRESERVE


def evaluate(root, mode):
    setup()
    torch.set_num_threads(2)
    out = root/mode
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    source = 'spatial_rgb' if mode.endswith('_rgb') else 'spatial_rank'
    state = load(root/source/'best.pt')
    model = PRESERVE[mode]().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(state['net'])
    result = dict(step=state['step'], **measure(model, load(root/'test.pt')['images']))
    save(state, out/'best.pt')
    write(dict(step=state['step'], steps=state['step'], source=source,
               device='cpu'), out/'progress.json')
    write(result, out/'test.json')
    print(mode, 'test', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain')
    parser.add_argument('mode', choices=list(PRESERVE))
    args = parser.parse_args()
    root = ROOT/args.domain
    with open(root/(args.mode+'.lock'), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluate(root, args.mode)
    if args.domain == 'UIEB':
        subprocess.run([sys.executable, '-u', 'efficiency.py', args.mode], check=True)
    subprocess.run([sys.executable, '-u', 'quality.py', args.mode], check=True)
