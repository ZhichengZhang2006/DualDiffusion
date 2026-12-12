"""Compare a smooth patch support with the existing hard support on auxiliary images."""
import argparse
import torch
from torch.nn import functional as F
from pairs import ROOT, CLIP, embed, save
from net import Student
from local_transfer import gain
from fit import setup, load, write


def taper(mask):
    # Smoothstep ramp strictly inside the accepted support. Retain full
    # amplitude across internal boundaries shared by adjacent accepted cells.
    support = F.interpolate(mask.float(), scale_factor=16, mode='nearest')
    weight = 0.
    for r in range(1, 6):
        weight = weight - .2*F.max_pool2d(-support, 2*r+1, stride=1, padding=r)
    return weight.square()*(3-2*weight)


@torch.no_grad()
def build(domain):
    import clip
    setup()
    root = ROOT/domain
    if (root/'feather.pt').exists():
        return
    train = load(root/'train.pt')
    local = load(root/'local.pt')
    ids = local['index']
    data = load(root/'targets.pt')
    coarse, final = data['coarse'][0], data['teacher_image'][0]
    del data
    student = Student().eval()
    student.load_state_dict(load(root/'student/best.pt')['net'])
    vlm, _ = clip.load(CLIP, device='cpu', jit=False)
    vlm.eval()
    text = train['text']
    def semantics(base, diff, ref):
        before, after = embed(vlm, torch.cat((base, (base+diff).clamp(0, 1)))).chunk(2)
        def margin(v):
            logits = v @ text.T
            return logits[:, 0]-logits[:, 1:].amax(1)
        return ((after-before)*ref).sum(1)+.25*(margin(after)-margin(before))
    from local_transfer import local_edit
    rows = []
    for i in range(0, len(ids), 4):
        ix = ids[i:i+4]
        x, y = train['images'][ix].float().div_(255).unbind(1)
        s = student(x).clamp(0, 1)
        t = coarse[i:i+4].float()
        delta = final[i:i+4].float()-t
        change = local_edit(t, s, y, delta)[0]
        area = local['mask'][i:i+4]
        soft = taper(area)
        proposal = change*soft
        a, b = gain(t, proposal, y), gain(s, proposal, y)
        # Reapply the same criterion after tapering. Each block is independent
        # in this score, so removing another block cannot affect its gain.
        keep = area & (torch.minimum(a, b) > .002)
        proposal *= F.interpolate(keep.float(), scale_factor=16, mode='nearest')
        ref = train['clip'][ix, 1]
        score = torch.minimum(semantics(t, proposal, ref), semantics(s, proposal, ref))
        rows.append(((s+proposal).clamp(0, 1).half(), keep, score, a, b))
        if i % 20 == 0:
            print('scored', i+len(ix), '/', len(ids), flush=True)
    target, mask, sem, a, b = [torch.cat(col) for col in zip(*rows)]
    good = mask.flatten(1).any(1)
    old = local['semantic']
    report = dict(images=int(good.sum()), cells=int(mask.sum()),
                  old_nonnegative_on_common=int(((old>=0) & good).sum()),
                  nonnegative=int(((sem>=0) & good).sum()),
                  improved=int(((sem>old) & good).sum()),
                  mean_semantic_change=float((sem-old)[good].sum()/good.sum().clamp_min(1)),
                  total_student_gain=float(b[mask].sum()),
                  previous_total_student_gain=float(local['student_gain'][local['mask']].sum()))
    print(report, flush=True)
    write(report, root/'feather.json')
    save(dict(index=ids, target=target, mask=mask, confidence=(sem/.003).sigmoid(),
              semantic=sem, teacher_gain=a, student_gain=b), root/'feather.pt')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('domain')
    build(p.parse_args().domain)
