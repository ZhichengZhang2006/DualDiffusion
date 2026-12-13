"""Train a global and regional colour predictor with relational CLIP supervision."""
import fcntl
import math

import torch
from torch.nn import functional as F

from fit import SEED, load, setup, write, measure
from pairs import ROOT, save
from scene_clip import SceneClip, SceneHead, regions, similarity, tiles
from train_transport import select
from luma_diffusion import LumaDiffusion, LumaHead, aligned_pairs
from region_diffusion import RegionDiffusion, RegionHead
from coupled_diffusion import CoupledDiffusion, CoupledHead, select_coupled

STEPS = 5600
VARIANTS = {'scene': ('scene_clip', SceneHead, SceneClip),
            'coupled': ('coupled_diff', CoupledHead, CoupledDiffusion),
            'region': ('region_diff', RegionHead, RegionDiffusion),
            'luma': ('luma_diff', LumaHead, LumaDiffusion)}


@torch.no_grad()
def cache(root, split, kind):
    if kind == 'coupled':
        data = cache(root, split, 'scene')
        (root/'luma_fit').mkdir(exist_ok=True)
        luma = cache(root, split, 'luma')
        for key in ('patches', 'target'):
            data[key] = torch.stack([data[key], luma[key]], 1)
        return data
    path = root/('luma_fit' if kind == 'luma' else 'scene_fit')/(split+'.pt')
    if path.exists():
        return load(path)
    data = load(root/(split+'.pt'))
    descriptors = load(root/(split+'_palette.pt'))[0]
    features, targets = [], []
    for batch in data['images'].split(8):
        x, y = batch.float().div_(255).unbind(1)
        a, b = aligned_pairs(x, y) if kind == 'luma' else (regions(x), tiles(y))
        features.append(a)
        targets.append(b)
    records = dict(desc=descriptors, patches=torch.cat(features), target=torch.cat(targets))
    if split == 'train':
        records['clip'] = data['clip'].float()
    save(records, path)
    return records


def objective(dc, local, target):
    if target.ndim == 4:
        dc = dc.expand(-1, 2, -1, -1).flatten(0, 1)
        local, target = local.flatten(0, 1), target.flatten(0, 1)
    mean = target.mean(1, keepdim=True)
    global_error = (dc-mean).square().mean((1, 2))
    spatial_error = (local-target+mean).square().mean((1, 2))
    energy = (global_error+.8*spatial_error)/.005
    return (energy+.8*(energy+.06).log()).mean()


def train(root, kind):
    setup()
    torch.set_num_threads(2)
    out = root/(kind+'_fit')
    out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():
        return
    data = cache(root, 'train', kind)
    val = cache(root, 'val', kind)
    model = VARIANTS[kind][1]()
    diffusion = kind != 'scene'
    if diffusion:
        raw, ref = data['clip'].unbind(1)
        delta = ref-raw
        delta = delta-delta.mean(0)
        _, basis = torch.linalg.eigh(delta.T @ delta)
        coords = delta @ basis[:, -8:]
        coords = coords/coords.std(0).clamp_min(1.e-5)
    model.center.copy_(data['desc'].mean(0))
    model.scale.copy_(data['desc'].std(0).clamp_min(.005))
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    first, best = 0, math.inf
    if (out/'last.pt').exists():
        state = load(out/'last.pt')
        model.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
        first, best = state['step'], state['score']
        torch.set_rng_state(state['rng'])
    print(root.name, 'fit from', first, flush=True)
    for i in range(first+1, STEPS+1):
        idx = torch.randint(len(data['desc']), (32 if diffusion else 64,))
        inputs = data['desc'][idx], data['patches'][idx]
        target = data['target'][idx]
        if diffusion:
            dc, local, code, velocity = model.train()(*inputs, target)
            aux = F.smooth_l1_loss(code, coords[idx])
            loss = objective(dc, local, target)+.25*velocity+.30*aux
        else:
            dc, local, features = model.train()(*inputs)
            raw, ref = data['clip'][idx].unbind(1)
            teacher = .5*similarity(raw)+.5*similarity(ref-raw)
            aux = F.mse_loss(similarity(features), teacher)
            loss = objective(dc, local, target)+.8*aux
        opt.param_groups[0]['lr'] = .002*(.55+.45*math.cos(math.pi*i/STEPS))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        if i % 100 == 0:
            with torch.no_grad():
                mean, grid, _ = model.eval()(val['desc'], val['patches'])
                score = float(objective(mean, grid, val['target']))
            if score < best:
                best = score
                save(dict(net=model.state_dict(), step=i, score=score), out/'best.pt')
            save(dict(net=model.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state(),
                      step=i, score=best), out/'last.pt')
            record = dict(step=i, steps=STEPS, device='cpu', score=score, best=best)
            if diffusion:
                record.update(semantic=float(aux.detach()), velocity=float(velocity.detach()))
            else:
                record['relation'] = float(aux.detach())
            write(record, out/'progress.json')
            if i % 800 == 0:
                print(root.name, record, flush=True)
            if (ROOT/'STOP').exists():
                return
    chosen = load(out/'best.pt')
    write(dict(step=chosen['step'], steps=STEPS, score=best, seed=SEED), out/'complete.json')
    print(root.name, 'selected', chosen['step'], best, flush=True)


def evaluate(root, kind):
    setup()
    torch.set_num_threads(2)
    mode, _, network = VARIANTS[kind]
    out = root/mode
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    net = network().eval()
    parent = load(root/'scale_adapt/best.pt')
    head = load(root/(kind+'_fit')/'best.pt')
    state = dict(parent['net'], mix=net.mix)
    state.update({'scene_head.'+k: v for k, v in head['net'].items()})
    net.load_state_dict(state)
    net.to(memory_format=torch.channels_last)
    write(dict(domain=root.name, seed=SEED, parent='scale_adapt', parent_step=parent['step'],
               mode=out.name), out/'config.json')
    write(dict(device='cpu', step=STEPS, steps=STEPS), out/'progress.json')
    selector = select_coupled if kind == 'coupled' else select
    summary = selector(net, load(root/'val.pt')['images'])
    chosen = summary['selected_before_clip']
    if kind not in ('luma', 'coupled'):
        chosen['spatial'] = chosen.pop('curve')
    print(root.name, 'validation', summary, flush=True)
    write(summary, out/'validation.json')
    save(dict(net=net.state_dict(), step=head['step']), out/'best.pt')
    result = dict(step=head['step'], **measure(net, load(root/'test.pt')['images']))
    write(result, out/'test.json')
    print(root.name, 'test', result, flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    for option in ('region', 'luma', 'coupled'):
        group.add_argument('--'+option, dest='kind', action='store_const', const=option)
    parser.set_defaults(kind='scene')
    parser.add_argument('domains', nargs='+')
    args = parser.parse_args()
    for domain in args.domains:
        if (ROOT/'STOP').exists():
            break
        folder = ROOT/domain
        (folder/'scene_fit').mkdir(exist_ok=True)
        with open(folder/(args.kind+'_fit.lock'), 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            train(folder, args.kind)
            if (folder/'scale_adapt/test.json').exists() and not (ROOT/'STOP').exists():
                evaluate(folder, args.kind)
