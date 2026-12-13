"""Solve the conditional tone model on training moments and test whole images."""
import fcntl
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent/'runs'


def fit_domain(root):
    import torch
    from fit import SEED, load, setup, measure, write
    from pairs import save
    from scene_policy import ScenePolicy, choose, solve
    from spectral_detail import context
    setup()
    torch.set_num_threads(2)
    out = root/'scene_policy'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    net = ScenePolicy().eval().to(memory_format=torch.channels_last)

    @torch.no_grad()
    def inputs(split):
        data = load(root/'scene_fit'/(split+'.pt'))
        desc, patches = data['desc'], data['patches']
        features = net.features(desc, context(net, desc, patches))
        if split == 'train':
            net.policy_center.copy_(features.mean(0))
            net.policy_scale.copy_(features.std(0).clamp_min(.01))
        x = torch.nn.functional.pad(net.normalize(features), (0, 1), value=1.)
        paths = sorted((root/'tone_projection').glob(split+'_*.pt'))
        moments = [torch.cat(group).double() for group in zip(*(load(p) for p in paths))]
        if len(moments) != 3 or any(len(m) != len(x) for m in moments):
            raise RuntimeError('Incomplete tone moments for '+root.name+'/'+split)
        return x.double(), *moments

    if not (out/'best.pt').exists():
        parent = load(root/'paired_refine/best.pt')
        net.load_state_dict(dict(net.state_dict(), **parent['net']))
        train = inputs('train')
        weights, levels = solve(*train)
        coeff, summary = choose(weights, levels, *inputs('val'))
        with torch.no_grad():
            net.policy.weight.copy_(coeff[:-1].T)
            net.policy.bias.copy_(coeff[-1])
        n = len(train[0])
        write(dict(domain=root.name, seed=SEED, parent='paired_refine',
                   parent_step=parent['step'], training_pairs=n), out/'config.json')
        write(summary, out/'validation.json')
        write(dict(steps=n, step=n, device='cpu'), out/'progress.json')
        save(dict(net=net.state_dict(), step=parent['step']), out/'best.pt')
        print(root.name, 'validation proxy', summary['selected'], flush=True)
    ck = load(out/'best.pt')
    net.load_state_dict(ck['net'])
    scores = dict(step=ck['step'], **measure(net, load(root/'test.pt')['images']))
    write(scores, out/'test.json')
    print(root.name, 'test', scores, flush=True)


def queue(domains):
    # Release all tensors between domains and let paired-data preparation
    # finish its high-memory window extraction before starting a new fit.
    pending = list(domains)
    while pending and not (ROOT/'STOP').exists():
        for name in pending.copy():
            root = ROOT/name
            if (root/'scene_policy/test.json').exists():
                pending.remove(name)
                break
            if not all((root/d/'test.json').exists() for d in ('paired_refine','tone_projection')):
                continue
            memory = Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]
            if int(memory) < 3200*1024:
                continue
            subprocess.run([sys.executable, '-u', __file__, '--domain', name], check=True)
            pending.remove(name)
            break
        else:
            time.sleep(30)


if __name__ == '__main__':
    if sys.argv[1] == '--domain':
        fit_domain(ROOT/sys.argv[2])
    else:
        with open(ROOT/'train_policy.lock', 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            queue(sys.argv[1:])
