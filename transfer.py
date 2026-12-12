"""Offline diffusion interventions on two bases, using paired training images only."""
import argparse
import fcntl
import torch
from torch.nn import functional as F

from net import Teacher, Student
from pairs import ROOT, CLIP, save, embed
from fit import SEED, load, setup, write


def score(x, ref):
    return -(x-ref).abs().mean((-3, -2, -1))


def actions(t0, t1, s0, y):
    # Estimate the optimal scalar on both bases separately. The smaller
    # nonnegative projection trades amplitude for cross-base agreement.
    full = t1-t0
    low = F.avg_pool2d(full, 2).repeat_interleave(2, 2).repeat_interleave(2, 3)
    d = torch.stack([low, full-low, full], dim=1)
    energy = d.square().mean((2, 3, 4), keepdim=True)
    def project(b):
        return (((y-b)[:, None]*d).mean((2, 3, 4), keepdim=True)/(energy+1e-6)).clamp(0, 1)
    scale = torch.minimum(project(t0), project(s0))
    return torch.cat((d, d*scale), 1)


def select(candidates, gain, threshold):
    best, k = gain.max(1)
    picked = candidates[torch.arange(len(k), device=k.device), k]
    return picked, (best > threshold).float(), k


@torch.no_grad()
def build(domain, device='cuda'):
    import clip
    setup()
    root = ROOT/domain
    if (root/'targets.pt').exists():
        return
    data = load(root/'train.pt')
    n = len(data['keys'])
    ids = torch.randperm(n, generator=torch.Generator().manual_seed(SEED))[:n//5]
    teacher, student = Teacher().to(device).eval(), Student().to(device).eval()
    teacher.load_state_dict(load(root/'teacher/final.pt')['net'])
    student.load_state_dict(load(root/'student/best.pt')['net'])
    vlm, _ = clip.load(CLIP, device=device, jit=False)
    vlm.eval()
    text = data['text'].to(device)
    def margin(v):
        sim = v @ text.T
        return sim[..., 0]-sim[..., 1:].amax(-1)
    generator = torch.Generator(device=device).manual_seed(SEED)
    collected, info = {}, []
    stats = torch.zeros(3, 3, dtype=torch.long)
    for i, ids_b in enumerate(ids.split(4)):
        x, y = data['images'][ids_b].to(device).float().div_(255).unbind(1)
        cx, cy = data['clip'][ids_b].to(device).unbind(1)
        noise = torch.randn(x.shape, device=x.device, generator=generator)
        t0, t1 = teacher.sample(x, cx, noise)
        s0 = student(x).clamp(0, 1)
        delta = actions(t0, t1, s0, y)
        tc = (t0[:, None]+delta).clamp(0, 1)
        sc = (s0[:, None]+delta).clamp(0, 1)
        gt = score(tc, y[:, None])-score(t0, y)[:, None]
        gs = score(sc, y[:, None])-score(s0, y)[:, None]
        both = torch.minimum(gt, gs)
        good = gt[:, :3] > .002
        stats += torch.stack([good, good & (gs[:, :3] < -.002),
                              good & (gs[:, :3] > .002)]).sum(1).cpu()
        # For each image evaluate the CLIP change on both bases. Compare the
        # direction towards this image's paired reference and a text margin.
        def semantic(base, variants):
            f = embed(vlm, base)
            other = embed(vlm, variants.flatten(0, 1)).view(len(base), -1, f.shape[-1])
            return ((other-f[:, None])*cy[:, None]).sum(-1) + .25*(margin(other)-margin(f)[:, None])
        sem = torch.minimum(semantic(t0, tc), semantic(s0, sc))
        # Keep the absolute dual-benefit floor independent of CLIP.
        safe = (both > .0002) & (sem >= -.002)
        guided = (both + .04*sem).masked_fill(~safe, -1.)
        weights = torch.ones_like(gs[:, 0])
        arms = {'teacher_image': (t1, weights), 'all_delta': (sc[:, 2], weights),
                'coarse': (t0, weights)}
        for tag, gains, tau in [('teacher_only', gt[:, :3], .002),
                                  ('student_only', gs[:, :3], .002),
                                  ('dual', both[:, :3], .002),
                                  ('projected', both, .0002), ('guided', guided, 0.)]:
            p, mask, k = select(sc, gains, tau)
            arms[tag] = p, mask
            if tag == 'guided':
                info.append(dict(index=ids_b, teacher=gt.cpu(), student=gs.cpu(),
                                 clip=sem.cpu(), action=k.cpu(), accepted=mask.cpu()))
        if i % 5 == 0 or (i+1)*4 >= len(ids):
            print(domain, device, 'scored', min((i+1)*4, len(ids)), '/', len(ids), flush=True)
        for tag, (p, w) in arms.items():
            collected.setdefault(tag, []).append((p.half().cpu(), w.cpu()))
    cache = dict(index=ids, decisions=info)
    for tag, chunks in collected.items():
        cache[tag] = tuple(torch.cat(v) for v in zip(*chunks))
    # Same number of auxiliary examples as the guided arm, sampled uniformly.
    mask = cache['guided'][1]
    random_mask = mask[torch.randperm(len(mask), generator=torch.Generator().manual_seed(SEED))]
    cache['random'] = (cache['all_delta'][0], random_mask)
    report = dict(n=len(ids), device=device, fixed_seed=SEED, ddim_steps=6, order=['low', 'high', 'full'],
                  teacher_positive=stats[0].tolist(), harmful_for_student=stats[1].tolist(),
                  positive_for_both=stats[2].tolist(),
                  accepted={k:int(cache[k][1].sum()) for k in list(collected)+['random']})
    print(report, flush=True)
    write(report, root/'selection.json')
    save(cache, root/'targets.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    if args.device == 'cpu':
        with open(ROOT/args.domain/'targets.lock', 'a') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            build(args.domain, args.device)
    else:
        build(args.domain)
