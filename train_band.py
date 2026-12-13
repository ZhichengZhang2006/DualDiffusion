"""Train the local velocity model with fresh crops from full training images."""
import fcntl
import math
import sys

from queue_jobs import DOMAINS, ROOT
from train_prism import queue

SIDE = 64
IMAGES = 8
VIEWS = 3


def prepare(root, model):
    import torch
    from image_features import shared_features
    from palette import describe
    from pyramid_detail import PyramidDetail
    from scene_clip import regions
    from spectral_detail import context
    from trajectory_patch import trajectory

    src = torch.load(str(root/'train.pt'), map_location='cpu', mmap=True)
    images = src['images'].cuda()
    scores = src['clip'].float() @ src['text'].float().T
    margin = scores[:, :, 0]-scores[:, :, 1:].amax(2)
    improvement = margin[:, 1]-margin[:, 0]
    trust = .7+.6*torch.sigmoid(improvement/improvement.std().clamp_min(.0001))
    # Only the frozen pyramid result is compacted. Targets keep their original bytes.
    base = torch.empty_like(images[:, 0], dtype=torch.float16)
    scenes, paths = [], []
    for start in range(0, len(images), 8):
        if (ROOT/'STOP').exists():
            return
        x = images[start:start+8, 0].float()/255
        with torch.no_grad(), shared_features():
            base[start:start+len(x)] = PyramidDetail.forward(model, x).clamp(0, 1)
            desc, cells = describe(x), regions(x)
            scenes.append(context(model, desc, cells))
            paths.append(trajectory(model.scene_head, desc, cells))
        if start%512 == 0:
            print(root.name, 'training features', start+len(x), 'of', len(images), flush=True)
    return images, base, torch.cat(scenes), torch.cat(paths), trust.cuda()


def crops(data):
    import torch
    images, base, scene, path, trust = data
    device = images.device
    idx = torch.randint(len(images), (IMAGES,), device=device).repeat_interleave(VIEWS)
    start = torch.randint(257-SIDE, (len(idx), 2), device=device)
    # Read the same five-pixel reflected halo that the full network uses.
    axis = torch.arange(-5, SIDE+5, device=device)
    source = 255-((start[..., None]+axis).abs()-255).abs()
    rows, cols = source.unbind(1)
    def take(x):
        return x.permute(0, 2, 3, 1)[idx[:, None, None], rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)
    pair = torch.cat([take(images[:, 0]).float()/255, take(base).float()], 1)
    ref = take(images[:, 1])[:, :, 5:-5, 5:-5].float()/255
    centres = torch.arange(-2, SIDE+2, device=device).float()+.5
    y, x = torch.meshgrid(centres, centres, indexing='ij')
    coords = (start[:, None, None].flip(-1)+torch.stack([x,y], -1))/128.-1
    return pair, scene[idx], path[idx], coords, ref, trust[idx]


def train(domain):
    import torch
    from band_path import BandPath, highpass
    from fit import SEED, setup, load, measure_final, write
    from joint import structure_loss
    from pairs import save
    from train_reflow import validate

    setup()
    root = ROOT/domain
    out = root/'band_path'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    parent = load(root/'choice_path/best.pt')
    net = BandPath().eval()
    net.load_state_dict(dict(net.state_dict(), **parent['net']))
    net.cuda().requires_grad_(False)
    head = net.patch.requires_grad_(True)
    steps = {'UIEB':1600, 'EUVP-d':3200, 'LSUI':3600, 'UFO':2800, 'EUVP-s':2400}[domain]
    write(dict(seed=SEED, domain=domain, parent='choice_path', parent_step=parent['step'],
               steps=steps, crop=SIDE, images=IMAGES, crops_per_image=VIEWS,
               parameters=sum(p.numel() for p in net.parameters())), out/'config.json')
    old, new = [], []
    for name, p in head.named_parameters():
        (new if name.startswith(('features.', 'velocity.')) else old).append(p)
    rates = (.000085, .0015)
    opt = torch.optim.AdamW([{'params': old}, {'params': new}], weight_decay=.002)
    first = 0
    if (out/'last.pt').exists():
        ck = load(out/'last.pt')
        head.load_state_dict(ck['head'])
        opt.load_state_dict(ck['opt'])
        first, best = ck['step'], ck['best']
        torch.cuda.set_rng_state(ck['gpu'])
    if first < steps:
        data = prepare(root, net)
        if data is None:
            return
        val = load(root/'val.pt')['images'].cuda()
        if first == 0:
            row = validate(net, val)
            best = row['score']
            write(dict(step=0, **row), out/'validation.json')
            save(dict(net=net.state_dict(), step=0), out/'best.pt')
            print(domain, 'parent', row, flush=True)
        for i in range(first+1, steps+1):
            pair, scene, path, coords, ref, trust = crops(data)
            opt.zero_grad(set_to_none=True)
            pred, velocity, detail = head(pair, scene, path, coords, ref, net.amount)
            err = pred-ref
            photo = err.square().mean((1, 2, 3)).reshape(IMAGES, VIEWS).mean(1)
            edge = highpass(err).abs().mean((1, 2, 3))
            structural = structure_loss(pred, ref)
            loss = (err.abs().mean()+3.5*photo.mean()+.017*(photo+.0002).log().mean()
                    +.78*structural+.34*(trust*edge).mean()+.006*(trust*velocity).mean())
            factor = min(1., i/80)*(.54+.46*math.cos(math.pi*i/steps))
            for group, rate in zip(opt.param_groups, rates):
                group['lr'] = rate*factor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), .8, error_if_nonfinite=True)
            opt.step()
            if i == 1 or i%200 == 0:
                row = dict(step=i, steps=steps, device='cuda', loss=float(loss.detach()),
                           velocity=float(velocity.detach().mean()), ssim_loss=float(structural.detach()),
                           detail_rms=float(detail.detach().square().mean().sqrt()))
                write(row, out/'progress.json')
                print(domain, row, flush=True)
            if i%400 == 0 or i == steps or (ROOT/'STOP').exists():
                row = validate(net, val)
                if row['score'] > best:
                    best = row['score']
                    write(dict(step=i, **row), out/'validation.json')
                    save(dict(net=net.state_dict(), step=i), out/'best.pt')
                print(domain, 'validation', i, row, flush=True)
                save(dict(head=head.state_dict(), opt=opt.state_dict(), step=i, best=best,
                          gpu=torch.cuda.get_rng_state()), out/'last.pt')
                if (ROOT/'STOP').exists():
                    return
        del data, val
    ck = load(out/'best.pt')
    net.load_state_dict(ck['net'])
    result = measure_final(net, load(root/'test.pt')['images'], out, ck['step'])
    write(result, out/'test.json')
    print(domain, 'test', result, flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 1:
        with open(ROOT/'band_queue.lock', 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            queue('band', 'choice')
    elif len(sys.argv) == 2 and sys.argv[1] in DOMAINS:
        train(sys.argv[1])
    else:
        raise SystemExit('Use train_band.py for all domains or supply one domain')
