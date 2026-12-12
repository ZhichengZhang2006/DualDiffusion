"""Four aligned views of one frozen RGB model, including their actual cost."""
import argparse
import fcntl
import subprocess
import sys

import torch
from bands import BandStudent
from fit import load, setup, write, measure
from pairs import ROOT, save


class Views(BandStudent):
    def forward(self, x):
        batch = torch.cat((x, x.flip(-1), x.flip(-2), x.flip((-1, -2))))
        a, b, c, d = super().forward(batch).chunk(4)
        return .25*(a+b.flip(-1)+c.flip(-2)+d.flip((-1, -2)))


def evaluate(domain):
    setup()
    torch.set_num_threads(2)
    root = ROOT/domain
    out = root/'views'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    source = load(root/'joint/best.pt')
    model = Views().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(source['net'])
    save(source, out/'best.pt')
    write(dict(mode='views', source='joint', views=4, device='cpu',
               step=source['step'], steps=3200), out/'progress.json')
    scores = dict(step=source['step'], **measure(model, load(root/'test.pt')['images']))
    print(scores, flush=True)
    write(scores, out/'test.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('domain')
    args = p.parse_args()
    with open(ROOT/args.domain/'views.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluate(args.domain)
        if args.domain == 'UIEB':
            subprocess.run([sys.executable, '-u', 'efficiency.py', 'views'], check=True)
        subprocess.run([sys.executable, '-u', 'quality.py', 'views'], check=True)
