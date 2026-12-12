"""One-pass decoder correction supervised by aligned predictions of a frozen model."""
import argparse
import fcntl
import time
import torch
from torch import nn
from torch.nn import functional as F

from bands import BandStudent
from fit import load, setup
from pairs import ROOT, save


def pack(x):
    return F.pixel_unshuffle(x, 2)


class Refine(nn.Module):
    def __init__(self):
        super().__init__()
        self.fuse = nn.Sequential(nn.Conv2d(56, 32, 1), nn.SiLU(),
                                  nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(32, 12, 1))
        nn.init.zeros_(self.fuse[-1].bias)
        nn.init.normal_(self.fuse[-1].weight, std=.001)

    def forward(self, decoded, x, s):
        raw = pack(torch.cat((x, s), 1))
        z = self.fuse(torch.cat([decoded, (raw-.5)*3], 1))
        fine = F.pixel_shuffle(z, 2)
        # Predict a strong high-frequency correction and a smaller tone shift.
        slow = F.avg_pool2d(fine, 5, stride=1, padding=2, count_include_pad=False)
        return s + .05*(fine-.8*slow)


class AlignedStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.joint = BandStudent()
        self.refine = Refine()

    def forward(self, x):
        h, w = x.shape[-2:]
        z = F.pad(x, (0, w % 2, 0, h % 2), mode='replicate')
        base, decoder = self.joint(z, return_decoder=True)
        return self.refine(decoder, z, base)[..., :h, :w]


@torch.no_grad()
def cache(domain):
    setup()
    torch.set_num_threads(2)
    root = ROOT/domain
    state = load(root/'joint/best.pt')
    model = BandStudent().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(state['net'])
    folder = root/'decoder'
    folder.mkdir(exist_ok=True)
    for split in ['train', 'val']:
        images = load(root/(split+'.pt'))['images']
        started = time.time()
        for start in range(0, len(images), 32):
            path = folder/f"{split}_{start:05d}.pt"
            if path.exists():
                continue
            rows = []
            for batch in images[start:start+32].split(2):
                x = batch[:, 0].float()/255
                if split == 'train':
                    x = torch.cat([x, x.flip(-1), x.flip(-2), x.flip((-1, -2))])
                s, h = model(x.contiguous(memory_format=torch.channels_last), return_decoder=True)
                if split == 'train':
                    a, b, c, d = s.chunk(4)
                    target = (a+b.flip(-1)+c.flip(-2)+d.flip((-1, -2)))*.25
                    rows.append((a.half(), h[:len(a)].half(), target.half()))
                else:
                    rows.append((s.half(), h.half()))
            save(dict(parent=state['step'], data=[torch.cat(v) for v in zip(*rows)]), path)
            print(domain, split, min(start+32, len(images)), len(images), time.time()-started, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('domain')
    domain = p.parse_args().domain
    with open(ROOT/domain/'decoder.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache(domain)
