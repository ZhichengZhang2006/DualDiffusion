"""Patchwise transfer from the same cached diffusion sample, without sampling again."""
import argparse
import fcntl

import torch
from torch.nn import functional as F

from fit import load, setup, write
from net import Student
from pairs import ROOT, CLIP, embed, save


def pool(z):
    return F.avg_pool2d(z.mean(1, keepdim=True), 16, 16)


def expand(z):
    return F.interpolate(z, scale_factor=16, mode='bilinear', align_corners=False)


def gain(base, change, y):
    after = (base+change).clamp(0, 1)
    return pool((base-y).abs() - (after-y).abs())


def local_edit(t, s, y, delta):
    # Suppress diffusion noise with an additional 8x8 colour band. Keep
    # the remaining detail and the original full edit as alternatives.
    low = F.avg_pool2d(delta, 2).repeat_interleave(2, 2).repeat_interleave(2, 3)
    smooth = F.interpolate(F.avg_pool2d(delta, 8), scale_factor=8,
                           mode='bilinear', align_corners=False)
    bands = [low, delta-low, delta, smooth, low-smooth]
    candidates, scores = [], []
    for band in bands:
        power = pool(band.square()) + .00001
        p = torch.minimum(pool((y-t)*band), pool((y-s)*band))
        change = expand((p/power).clamp(0, 1))*band
        value = torch.minimum(gain(t, change, y), gain(s, change, y))
        candidates.append(change)
        scores.append(value)
    scores = torch.cat(scores, 1)
    # Interpolate winner masks, then re-estimate both gains on the actual blend.
    best, idx = scores.max(1, keepdim=True)
    votes = torch.zeros_like(scores).scatter_(1, idx, (best > .002).float())
    edit = sum(c*w for c, w in zip(candidates, expand(votes).split(1, 1)))
    a, b = gain(t, edit, y), gain(s, edit, y)
    keep = torch.minimum(a, b) > .002
    return edit, keep, a, b, idx


@torch.no_grad()
def build(domain, device):
    import clip
    setup()
    folder = ROOT/domain
    if (folder/'local.pt').exists():
        return
    train = load(folder/'train.pt')
    cache = load(folder/'targets.pt')
    ids = cache['index']
    t0, t1 = cache['coarse'][0], cache['teacher_image'][0]
    del cache
    student = Student().to(device).eval()
    student.load_state_dict(load(folder/'student/best.pt')['net'])
    model, _ = clip.load(CLIP, device=device, jit=False)
    model.eval()
    text = train['text'].to(device)
    def semantic_gain(base, change, ref):
        f0, f1 = embed(model, torch.cat([base, (base+change).clamp(0, 1)])).chunk(2)
        def margin(f):
            sim = f @ text.T
            return sim[:, 0]-sim[:, 1:].amax(1)
        return ((f1-f0)*ref).sum(1) + .25*(margin(f1)-margin(f0))
    rows = []
    for i in range(0, len(ids), 4):
        sel = ids[i:i+4]
        x, y = train['images'][sel].to(device).float().div_(255).unbind(1)
        t = t0[i:i+4].to(device).float()
        d = t1[i:i+4].to(device).float()-t
        s = student(x).clamp(0, 1)
        edit, mask, a, b, idx = local_edit(t, s, y, d)
        ref = train['clip'][sel, 1].to(device)
        # Semantic reliability is measured globally on the retained support.
        retained = edit*F.interpolate(mask.float(), scale_factor=16, mode='nearest')
        sem = torch.minimum(semantic_gain(t, retained, ref), semantic_gain(s, retained, ref))
        confidence = (sem/.003).sigmoid()
        rows.append([(s+edit).clamp(0, 1).half().cpu(), mask.cpu(), confidence.cpu(),
                     a.cpu(), b.cpu(), idx.cpu(), sem.cpu()])
        if i % 20 == 0:
            print('scored', domain, i+len(sel), len(ids), flush=True)
    target, mask, confidence, a, b, idx, sem = [torch.cat(col) for col in zip(*rows)]
    both = mask.flatten(1).any(1)
    summary = dict(n=len(ids), device=device, threshold=.002, cell=16, images=int(both.sum()),
                   cells=mask.numel(), accepted=int(mask.sum()),
                   per_band=torch.bincount(idx[mask], minlength=5).tolist(),
                   clip_nonnegative=int(((sem >= 0) & both).sum()),
                   mean_confidence=float(confidence[both].mean()) if both.any() else 0.,
                   mean_student_gain=float(b[mask].mean()) if mask.any() else 0.,
                   mean_teacher_gain=float(a[mask].mean()) if mask.any() else 0.)
    print(summary, flush=True)
    write(summary, folder/'local.json')
    save(dict(index=ids, target=target, mask=mask, confidence=confidence, semantic=sem,
              teacher_gain=a, student_gain=b, band=idx), folder/'local.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--scheduled', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.scheduled:
        build(args.domain, args.device)
    else:
        with open(ROOT/args.domain/'local_targets.lock', 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            build(args.domain, args.device)
