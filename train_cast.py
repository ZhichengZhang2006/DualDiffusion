"""Collect full-image training residuals, fit the cast map and score held-out images."""
import fcntl
import sys
import time

import torch
from cast_path import CastPath, fit_cast
from fit import SEED, load, setup, write, measure
from lean_path import LeanPath
from pairs import ROOT, save


@torch.inference_mode()
def collect(root, split, model):
    images = torch.load(str(root/(split+'.pt')), map_location='cpu', mmap=True)['images']
    batches = []
    for start in range(0, len(images), 64):
        if (ROOT/'STOP').exists():
            return
        cache = root/'cast_path'/f'{split}_{start:06}.pt'
        if not cache.exists():
            values = []
            block = images[start:start+64]
            for batch in block.split(6):
                x, ref = batch.float().div_(255).unbind(1)
                err = ref-LeanPath.forward(model, x).clamp(0, 1)
                values.append((model.code(x), err.mean((2,3)), err.square().mean((1,2,3))))
            save(tuple(torch.cat(v) for v in zip(*values)), cache)
            print(root.name, split, start+len(block), 'of', len(images), flush=True)
        batches.append(load(cache))
    return tuple(torch.cat(v) for v in zip(*batches))


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'cast_path'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    model = CastPath().eval().to(memory_format=torch.channels_last)
    if not (out/'best.pt').exists():
        parent = load(root/'lean_path/best.pt')
        model.load_state_dict(dict(model.state_dict(), **parent['net']))
        write(dict(domain=root.name, seed=SEED, parent='lean_path', parent_step=parent['step'],
                   parameters=sum(p.numel() for p in model.parameters())), out/'config.json')
        train = collect(root, 'train', model)
        if train is None:
            return
        val = collect(root, 'val', model)
        if val is None:
            return
        stats = fit_cast(model, train, val)
        write(stats, out/'validation.json')
        n = stats['n_train']
        write(dict(steps=n, step=n, device='cpu'), out/'progress.json')
        save(dict(net=model.state_dict(), step=parent['step']), out/'best.pt')
        print(root.name, 'validation', stats, flush=True)
    best = load(out/'best.pt')
    model.load_state_dict(best['net'])
    row = dict(step=best['step'], **measure(model, load(root/'test.pt')['images']))
    write(row, out/'test.json')
    print(root.name, 'test', row, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_cast.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(sys.argv[1:])
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if (ROOT/domain/'lean_path/test.json').exists():
                    run(ROOT/domain)
                    pending.remove(domain)
                    break
            else:
                time.sleep(30)
