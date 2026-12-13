"""Teach an RGB-only selector by scoring alternative restorations with frozen CLIP."""
import fcntl
import sys

from queue_jobs import DOMAINS, ROOT
from train_prism import queue


def collect(root, out, model):
    import clip
    import torch
    from fit import load, write
    from pairs import CLIP, embed, save
    from veil_path import immerse
    train = torch.load(str(root/'train.pt'), map_location='cpu', mmap=True)
    text = train['text'].float().cuda()
    prompts = text[:1]-text[1:]
    encoder = None
    data = []
    n = len(train['images'])
    for start in range(0, n, 128):
        if (ROOT/'STOP').exists():
            return
        path = out/f'preferences_{start:06}.pt'
        if not path.exists():
            if encoder is None:
                encoder, _ = clip.load(CLIP, device='cuda', jit=False)
                encoder.eval().requires_grad_(False)
            block = []
            for i in range(start, min(start+128, n), 8):
                x, y = train['images'][i:i+8].cuda().float().div_(255).unbind(1)
                ref = train['clip'][i:i+len(x), 1].float().cuda()
                # Preserve all native pairs and add a deeper view for one in four.
                x = torch.cat([x, immerse(x[::4], y[::4])])
                y = torch.cat([y, y[::4]])
                ref = torch.cat([ref, ref[::4]])
                base, delta, features = model.choices(x)
                alternatives = (base[:, None]+delta).clamp(0, 1)
                images = torch.cat([base[:, None], alternatives], 1)
                embeddings = embed(encoder, images.flatten(0, 1)).reshape(len(x), 5, -1)
                change = embeddings[:, 1:]-embeddings[:, :1]
                semantic = (change*ref[:, None]).sum(2)
                # Low-contrast, oversaturated and blurry descriptions compete
                # with the clear prompt. Retain a separate penalty for excess colour.
                haze, saturation, blur = (change @ prompts.T).unbind(2)
                margin = .4*haze+.3*saturation+.3*blur+.25*saturation.clamp_max(0)
                mse = (images-y[:, None]).square().mean((2, 3, 4))
                fidelity = -10*((mse[:, 1:]+.0001)/(mse[:, :1]+.0001)).log10()
                block.append(torch.cat([features, semantic, margin, fidelity], 1).cpu())
            save(torch.cat(block), path)
        data.append(load(path))
        progress = dict(step=min(n, start+128), steps=n, device='cuda')
        write(progress, out/'progress.json')
        print(root.name, 'CLIP preferences', progress, flush=True)
    return torch.cat(data)


def learn(model, rows):
    import torch
    from torch.nn import functional as F
    features, semantic, margin, fidelity = rows.split([101, 4, 4, 4], 1)
    model.location.copy_(features.mean(0))
    model.spread.copy_(features.std(0).clamp_min(.0001))
    # Normalize about no change, so the unchanged image keeps a fixed zero logit.
    def relative(x, floor):
        return (x/x.square().mean().sqrt().clamp_min(floor)).clamp(-3, 3)
    score = (.8*relative(semantic,.001)+.9*relative(margin,.0005)
             +1.2*relative(fidelity,.05))
    x = F.pad(model.selector_inputs(features).double(), (0, 1), value=1.)
    gram = x.T @ x
    gram.diagonal()[:-1].add_(.06*len(x))
    weights = torch.linalg.solve(gram, x.T @ score.double())
    model.preference.weight.copy_(weights[:-1].T)
    model.preference.bias.copy_(weights[-1])
    return dict(examples=len(x), training_logit_rmse=float((x@weights-score).square().mean().sqrt()),
                mean_weights=model.mixture(features).mean(0).tolist())


def calibrate(model, stats, depth):
    import torch
    error, local = stats.unbind(1)
    strengths = torch.linspace(0., 2., 21, dtype=torch.double)
    best = -1.
    for cut in (.3, .5, .7, .9, 1.1, 1.3, 1.5, 1.7):
        gain = torch.sigmoid(5*(depth-cut))[:, None]*strengths
        def delta(mat):
            return gain*(2*mat[:, 0, 1:]+gain*mat[:, 1, 1:])
        diff = delta(error)
        p = -10*(1+diff/error[:, 0, :1].clamp_min(1.e-10)).clamp_min(1.e-9).log10()
        m = 65025*diff.mean(0)
        s = delta(local).mean(0)
        ok = (p.mean(0) >= -.023) & (m <= .9) & (s <= .00036)
        amount = 255*error[:, 1, 1:].clamp_min(0).sqrt()*gain
        utility = amount.log1p().mean(0)+1.5*p.mean(0)-16*s
        i = int(utility.masked_fill(~ok, -torch.inf).argmax())
        if utility[i] > best:
            best = float(utility[i])
            model.strength.fill_(strengths[i])
            model.onset.fill_(cut)
            row = dict(n=len(depth), before_clipping=True, onset=cut, strength=float(strengths[i]),
                       delta_psnr=float(p[:, i].mean()), delta_mse=float(m[i]),
                       structure_cost=float(s[i]), mean_gain=float(gain[:, i].mean()))
    return row


def train(domain):
    import torch
    from choice_path import ChoicePath
    from fit import SEED, setup, load, write, measure_final
    from pairs import save
    from train_gradient import moments
    setup()
    root = ROOT/domain
    out = root/'choice_path'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    model = ChoicePath().eval().requires_grad_(False)
    if not (out/'best.pt').exists():
        parent = load(root/'slope_path/best.pt')
        model.load_state_dict(dict(model.state_dict(), **parent['net']))
        rows = collect(root, out, model.cuda())
        if rows is None:
            return
        cfg = dict(seed=SEED, domain=domain, parent='slope_path', parent_step=parent['step'],
                   **learn(model.cpu(), rows))
        write(cfg, out/'config.json')
        print(domain, 'selector fit', cfg, flush=True)
        val = load(root/'scene_fit/val.pt')
        depth = torch.cat([model.severity(a,b) for a,b in
                           zip(val['desc'].split(64), val['patches'].split(64))])
        model.cuda()
        def directions(x):
            base, edits, features = model.choices(x)
            return base, (model.correction(edits, features),)
        stats = moments(root, directions, out, 'cuda')
        if stats is None:
            return
        info = calibrate(model.cpu(), stats, depth)
        write(info, out/'validation.json')
        save(dict(net=model.state_dict(), step=len(rows)), out/'best.pt')
        print(domain, 'selected', info, flush=True)
    ck = load(out/'best.pt')
    model.load_state_dict(ck['net'])
    result = measure_final(model.cuda(), load(root/'test.pt')['images'], out, ck['step'])
    write(result, out/'test.json')
    print(domain, 'test', result, flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 1:
        with open(ROOT/'choice_queue.lock', 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            queue('choice', 'slope')
    elif len(sys.argv) == 2 and sys.argv[1] in DOMAINS:
        train(sys.argv[1])
    else:
        raise SystemExit('Use train_choice.py for all domains or supply one domain')
