"""Train mid-scale colour transport, then select its effect on the held-out split."""
import fcntl
import sys

import torch

from fit import SEED, load, setup, write, measure
from pairs import ROOT, save
from pyramid_detail import PyramidDetail, pyramid, statistics
from spectral_detail import context, inputs
from train_detail import STEPS, select, train


@torch.no_grad()
def prepare(root, split, net):
    path = root/'pyramid_fit'/(split+'.pt')
    if path.exists():
        return load(path)
    scene = load(root/'scene_fit'/(split+'.pt'))
    codes = context(net, scene['desc'], scene['patches'])
    features, stats = [], []
    for batch in load(root/(split+'.pt'))['images'].split(8):
        low, bands = pyramid(batch.flatten(1, 2).float()/255)
        cov = statistics(bands)
        features.append(inputs(low[:, :3], cov[..., :3, :3]))
        stats.append(cov)
    result = torch.cat(features), codes, torch.cat(stats)
    save(result, path)
    return result


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'pyramid_detail'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    net = PyramidDetail().eval()
    # Only the frozen regional conditioning is used during training.
    parent = load(root/'region_diff/best.pt')
    net.load_state_dict(dict(net.state_dict(), **parent['net']))
    train(root, net, name='pyramid_fit', prepare=prepare, head='middle')
    if (ROOT/'STOP').exists() or not (root/'offset_fit/test.json').exists():
        return
    parent = load(root/'offset_fit/best.pt')
    net.load_state_dict(dict(net.state_dict(), **parent['net']))
    best = load(root/'pyramid_fit/best.pt')
    net.middle.load_state_dict(best['net'])
    net.eval().to(memory_format=torch.channels_last)
    write(dict(seed=SEED, domain=root.name, mode=out.name, parent='offset_fit',
               parent_step=parent['step'], steps=STEPS), out/'config.json')
    write(dict(step=STEPS, steps=STEPS, device='cpu'), out/'progress.json')
    if (out/'best.pt').exists() and (out/'validation.json').exists():
        net.load_state_dict(load(out/'best.pt')['net'])
    else:
        summary = select(net, load(root/'val.pt')['images'], buffer='blend')
        print(root.name, 'validation', summary, flush=True)
        write(summary, out/'validation.json')
        save(dict(net=net.state_dict(), step=best['step']), out/'best.pt')
    result = dict(step=best['step'], **measure(net, load(root/'test.pt')['images']))
    write(result, out/'test.json')
    print(root.name, 'test', result, flush=True)


if __name__ == '__main__':
    for domain in sys.argv[1:]:
        if (ROOT/'STOP').exists():
            break
        with open(ROOT/domain/'pyramid_fit.lock', 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run(ROOT/domain)
