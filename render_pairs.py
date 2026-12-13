"""Stream the frozen pyramid model's paired training and validation predictions."""
import fcntl
import sys

import torch

from fit import load, setup, write
from pairs import ROOT, save
from pyramid_detail import PyramidDetail

CHUNK = 96


@torch.no_grad()
def run(root):
    setup()
    torch.set_num_threads(2)
    dest = root/'pyramid_pairs'
    dest.mkdir(exist_ok=True)
    src = load(root/'pyramid_detail/best.pt')
    net = PyramidDetail().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(src['net'])
    for split in ('train', 'val'):
        folder = dest/split
        folder.mkdir(exist_ok=True)
        if (folder/'complete.json').exists():
            continue
        images = load(root/(split+'.pt'))['images']
        for start in range(0, len(images), CHUNK):
            if (ROOT/'STOP').exists():
                return
            path = folder/f'{start:06}.pt'
            if path.exists():
                continue
            values = []
            for x in images[start:start+CHUNK, 0].split(6):
                values.append(net(x.float()/255).clamp(0, 1).half())
            save(torch.cat(values), path)
            print(root.name, split, min(len(images), start+CHUNK), 'of', len(images), flush=True)
        write(dict(source='pyramid_detail', step=src['step'], split=split, n=len(images),
                   chunk=CHUNK, storage='float16'), folder/'complete.json')
        del images


if __name__ == '__main__':
    for domain in sys.argv[1:]:
        if (ROOT/'STOP').exists():
            break
        with open(ROOT/domain/'pyramid_pairs.lock', 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run(ROOT/domain)
