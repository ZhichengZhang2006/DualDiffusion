"""Train a compact colour decoder on a frozen RGB student and cached corrections."""
import argparse
import fcntl
import torch
from torch import nn
from torch.nn import functional as F
from pairs import ROOT, save
from net import Student
from fit import load, setup


def features(x, s):
    # Paired brightness, local colour change and residual contrast per cell.
    pair = torch.cat([x, s], dim=1)
    mean = F.avg_pool2d(pair, 16, stride=16, ceil_mode=True)
    smooth = F.interpolate(mean, size=x.shape[-2:], mode='bilinear', align_corners=False)
    spread = F.avg_pool2d((pair-smooth).abs(), 16, stride=16, ceil_mode=True)
    diff = mean[:, 3:]-mean[:, :3]
    return torch.cat([(mean-.5)*3, diff*4, spread*12], dim=1)


class Colour(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(15, 32, 1), nn.SiLU(),
                                  nn.Conv2d(32, 32, 3, padding=1), nn.SiLU())
        self.scene = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 16))
        self.head = nn.Sequential(nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(48, 4, 1))
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight, std=.002)

    def forward(self, f):
        h = self.stem(f)
        desc = torch.cat((h.mean((2, 3)), h.std((2, 3), unbiased=False)), 1)
        code = self.scene(desc)
        dense = code[:, :, None, None].expand(-1, -1, *f.shape[-2:])
        out = self.head(torch.cat([h, dense], 1))
        benefit = out[:, 3:].sigmoid()
        correction = .12*out[:, :3].tanh()*(.4+.6*benefit)
        return correction, benefit, code


class ColourStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb = Student()
        self.colour = Colour()

    def forward(self, x):
        s = self.rgb(x).clamp(0, 1)
        edit = self.colour(features(x, s))[0]
        return s+F.interpolate(edit, size=x.shape[-2:], mode='bilinear', align_corners=False)


@torch.no_grad()
def encode(domain):
    setup()
    torch.set_num_threads(2)
    root = ROOT/domain
    model = Student().eval().to(memory_format=torch.channels_last)
    ckpt = load(root/'student/best.pt')
    model.load_state_dict(ckpt['net'])
    for split in ('train', 'val'):
        path = root/(split+'_colour.pt')
        if path.is_file():
            continue
        data = load(root/(split+'.pt'))
        rows = []
        for i, batch in enumerate(data['images'].split(2)):
            x, y = batch.float().div_(255).unbind(1)
            s = model(x).clamp(0, 1)
            residual = y-s
            rows.append((features(x, s), F.avg_pool2d(residual, 16),
                         residual.square().mean((1, 2, 3)), F.avg_pool2d(s, 16)))
            if i % 64 == 0:
                print(domain, split, i*2+len(x), len(data['keys']), flush=True)
        f, err, mse, base = [torch.cat(col) for col in zip(*rows)]
        cache = dict(features=f, residual=err, mse=mse, base=base, step=ckpt['step'])
        if split == 'train':
            # Distil paired CLIP change directions into the scene representation.
            vec = data['clip'][:, 1]-data['clip'][:, 0]
            centered = vec-vec.mean(0)
            _, _, axes = torch.linalg.svd(centered, full_matrices=False)
            coords = centered @ axes[:16].T
            cache['semantic'] = (coords/coords.std(0).clamp_min(.001)).clamp(-3, 3)
        save(cache, path)
        print('saved', path, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('domain')
    args = p.parse_args()
    with open(ROOT/args.domain/'encode.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        encode(args.domain)
