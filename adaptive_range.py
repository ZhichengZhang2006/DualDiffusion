"""Allocate contrast to atypical inputs and measure changes in a single pass."""
import torch

from anchors import smooth
from edge_budget import center, gray, rms
from palette import describe
from pyramid_detail import PyramidDetail


class AdaptiveRange(PyramidDetail):
    def stages(self, x):
        base, bands = self.bands(x)
        mid = (base+sum(w*b for w, b in zip(self.blend.unbind(), bands))).clamp(0, 1)
        # The distance and both quantiles were fit only on training inputs.
        d = self.distance(describe(x))
        pos = ((d-self.bounds[0])/(self.bounds[1]-self.bounds[0]).clamp_min(.01)).clamp(0, 1)
        weight = (.08+.92*pos.square())[:, None, None, None]
        lum = gray(mid)
        dev = center(lum)
        scale = rms(dev).clamp_min(.10)
        z = dev/scale
        # Move the two shoulders further apart without shifting midtones.
        shoulder = .052*z.tanh()*torch.sigmoid(4*(z.abs()-1.55))
        # Scale colour differences about the estimated cast, not neutral grey.
        chroma = center(mid-lum)
        missing = (self.anchor[:, 3:4]/rms(chroma)-1).clamp(0, 1)
        colour = (.08+.13*missing)*chroma
        # Require agreement between input and restored high frequencies.
        a = gray(x)
        a, b = a-smooth(a, 3), lum-smooth(lum, 3)
        aa, bb, ab = smooth(torch.cat([a*a, b*b, a*b], 1), 5).chunk(3, 1)
        trust = (ab/((aa+.000025)*(bb+.00005)).sqrt()).clamp(0, 1)
        edge = .27*trust*b/(1+bb/.004)
        change = center(shoulder+colour+edge)
        edit = change*weight*((4./255)/rms(change)).clamp_max(1)
        return base, mid, (mid+edit).clamp(0, 1), weight.flatten()

    def forward(self, x):
        return self.stages(x)[2]


@torch.inference_mode()
def compare(model, images):
    import numpy as np
    from skimage.metrics import structural_similarity
    stats, scores = [], []
    for batch in images.split(8):
        x, y = batch.float().div_(255).unbind(1)
        first, mid, result, w = model.stages(x)
        errors = [(v-y).square().mean((1, 2, 3))*65025 for v in (first, mid, result)]
        stats.append(torch.stack([*errors, w, 255*rms(result-mid).flatten()], 1))
        for ref, out in zip(y.movedim(1, -1).numpy(), result.movedim(1, -1).numpy()):
            scores.append(structural_similarity(ref, out, channel_axis=2, data_range=1, win_size=5))
    e0, e1, e2, w, size = torch.cat(stats).double().unbind(1)
    def compare_rows(a, b):
        delta = 10*(a.clamp_min(1.e-10)/b.clamp_min(1.e-10)).log10()
        def describe_rows(i):
            return dict(n=len(i), better=int((b[i]<a[i]).sum()), mse=float(a[i].mean()),
                        delta_mse=float((b[i]-a[i]).mean()), delta_psnr=float(delta[i].mean()),
                        median_delta_mse=float((b[i]-a[i]).quantile(.5)))
        order = a.argsort()
        return dict(overall=describe_rows(order),
                    by_increasing_parent_mse=[describe_rows(i) for i in order.tensor_split(4)])
    changes = dict(pyramid=compare_rows(e0, e1), contrast=compare_rows(e1, e2),
                   mean_weight=float(w.mean()), mean_edit_rms=float(size.mean()))
    return dict(n=len(scores), hw=[256, 256], psnr=float((10*(65025/e2.clamp_min(1.e-10)).log10()).mean()),
                ssim=float(np.mean(scores)), mse=float(e2.mean())), changes
