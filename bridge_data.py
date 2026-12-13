"""Store sufficient statistics at the spatial diffusion stage of the full restorer."""
import fcntl
import sys
import torch
from torch.nn import functional as F

from bridge_path import BridgePath
from field_clip import statistics, margins, reduce8
from fit import SEED, setup, load, write
from pairs import ROOT, save


class Capture(BridgePath):
    def solve_field(self, h, condition, source, mean):
        clean = self.rollout(h, condition)
        self.capture = h, source, mean, clean
        return clean


@torch.no_grad()
def collect(net, pairs):
    x, y = pairs.float().div_(255).unbind(1)
    final = net(x).clamp(0, 1)
    h, source, mean, clean = net.capture
    net.capture = None
    texture = source-F.interpolate(mean, source.shape[2:], mode='bilinear', align_corners=False)
    # Propagate errors from the output of the entire enhancement pipeline.
    err = final-y
    moments = reduce8(torch.cat([err, err*texture, texture, texture.square()], 1))
    ym, ys = statistics(y)
    _, ss = statistics(source)
    target = torch.cat([((ym-mean)/.05).clamp(-3, 3),
                        ((ys/ss).log()/.25).clamp(-2, 2)], 1)
    mse = err.square().mean((1, 2, 3))
    return h.half(), clean.half(), target.half(), moments, mse


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'bridge_fit'
    out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():
        return
    parent = load(root/'response_path/best.pt')
    model = Capture().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(dict(model.state_dict(), **parent['net']))
    meta = dict(seed=SEED, parent='response_path', parent_step=parent['step'],
                parameters=sum(p.numel() for p in model.parameters()))
    write(meta, out/'config.json')
    print(root.name, meta, flush=True)
    for split in ['val', 'train']:
        source = torch.load(str(root/(split+'.pt')), map_location='cpu', mmap=True)
        images = source['images']
        if split == 'train':
            save(margins(source['clip'].float(), source['text'].float()), out/'margins.pt')
        for start in range(0, len(images), 64):
            if (ROOT/'STOP').exists():
                return
            cache = out/f'{split}_{start:06}.pt'
            if cache.exists():
                continue
            block = images[start:start+64]
            items = [collect(model, v) for v in block.split(6)]
            save(tuple(torch.cat(t) for t in zip(*items)), cache)
            print(root.name, split, start+len(block), 'of', len(images), flush=True)
            write(dict(split=split, images=start+len(block), total=len(images)), out/'progress.json')
        meta[split] = len(images)
    write(meta, out/'complete.json')


if __name__ == '__main__':
    with open(ROOT/'bridge_data.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for domain in sys.argv[1:]:
            if (ROOT/'STOP').exists():
                break
            run(ROOT/domain)
