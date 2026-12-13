"""Bound per-image changes to the trained edge model at inference."""
import torch
from anchors import smooth
from edge_clip import EdgeClip
from palette import describe


def gray(x):
    return .299*x[:, :1]+.587*x[:, 1:2]+.114*x[:, 2:]


def center(x):
    return x-x.mean((2, 3), keepdim=True)


def rms(x):
    return x.square().mean((1, 2, 3), keepdim=True).clamp_min(1.e-10).sqrt()


class EdgeBudget(EdgeClip):
    def both(self, x):
        desc = describe(x)
        base = super().forward(x, desc).clamp(0, 1)
        d = self.distance(desc)
        novelty = ((d-self.bounds[0])/(self.bounds[1]-self.bounds[0]).clamp_min(.01))
        novelty = novelty.clamp(0, 1)[:, None, None, None]
        raw, y = gray(x), gray(base)
        # Protect smooth water and weakly supported edges. The common detail
        # can never exceed the smaller signed response of the two images.
        a, b = (v-smooth(v, 3) for v in (raw, y))
        common = torch.minimum(a, b).clamp_min(0)+torch.maximum(a, b).clamp_max(0)
        energy = smooth(common.square(), 5)
        detail = common*(energy/(energy+.00012))/(1+energy/.004)
        # Stretch the shoulders of the luminance distribution, leaving midtones
        # close to the backbone output. Preserve the average colour cast.
        u = center(y)
        z = u/rms(u).clamp_min(.10)
        shoulder = .042*z.tanh()*torch.sigmoid(4*(z.abs()-1.75))
        chroma = center(base-y)
        weak_colour = (self.anchor[:, 3:4]/rms(chroma)-1).clamp(0, 1)
        colour = (.09+.12*weak_colour)*chroma
        edit = center(shoulder+.32*detail+colour)
        # The budget is in RGB units on [0, 1]. Clipping cannot increase
        # distance from the clipped backbone image.
        budget = (1.5+2*novelty)/255
        applied = edit*(budget/rms(edit)).clamp_max(1)
        return base, (base+applied).clamp(0, 1), budget

    def forward(self, x):
        return self.both(x)[1]


@torch.inference_mode()
def compare(model, images):
    """Compute paired deltas in the same pass as the independent test."""
    import numpy as np
    from skimage.metrics import structural_similarity
    rows, changes = [], []
    for batch in images.split(8):
        x, y = batch.float().div_(255).unbind(1)
        base, pred, budget = model.both(x)
        after = (pred-y).square().mean((1, 2, 3))
        before = (base-y).square().mean((1, 2, 3))
        diff = torch.stack([65025*(after-before),
                            10*(before.clamp_min(1.e-12)/after.clamp_min(1.e-12)).log10(),
                            255*rms(pred-base).flatten(), 255*budget.flatten()], 1)
        changes.append(diff)
        for err, ref, out in zip(after.tolist(), y.movedim(1, -1).numpy(),
                                 pred.movedim(1, -1).numpy()):
            rows.append([-10*np.log10(max(err, 1.e-12)),
                         structural_similarity(ref, out, channel_axis=2, data_range=1, win_size=5),
                         err*65025])
    psnr, ssim, mse = np.mean(rows, axis=0).tolist()
    dm, dp, size, cap = torch.cat(changes).unbind(1)
    summary = dict(n=len(rows), mse_delta=float(dm.mean()), psnr_delta=float(dp.mean()),
                   improved=int((dm<0).sum()), mean_rms=float(size.mean()),
                   max_rms=float(size.max()), mean_budget=float(cap.mean()))
    return dict(n=len(rows), hw=[256, 256], psnr=psnr, ssim=ssim, mse=mse), summary
