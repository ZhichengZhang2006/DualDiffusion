"""Cross-resolution supervision for training and optional adaptive contrast."""
import torch
from torch.nn import functional as F

from grid_clip import GridClip, GridAnchor
from palette import describe


def build(root):
    from fit import load
    model = GridClip()
    parent = load(root/'grid_clip/best.pt')
    model.load_state_dict(parent['net'])
    return model, parent['step']


def cross_scale(model, x, y, z, margins, structure_loss):
    # Use only the main pairs. The two auxiliary images keep their original
    # lattice for transfer from the independent diffusion teacher.
    x, y, z = x[:-2], y[:-2], z[:-2]
    size = (160, 192, 224, 288)[int(torch.randint(4, ()))]
    def resize(v, side):
        return F.interpolate(v, (side, side), mode='bilinear', align_corners=False,
                             antialias=True)
    # Rotate the sampling grid independently of the native view.
    a, b = [resize(v.flip(-1), size) for v in (x, y)]
    p, diffusion, semantic = model(a, None, b, margins[:-2])
    err = (p-b).square().mean((1, 2, 3))
    paired = (p-b).abs().mean()+.4*structure_loss(p, b)+2*err.mean()
    paired = paired+.012*(err+.0001).log().mean()+.025*diffusion+.01*semantic

    # Compare colour corrections, not resampled image edges. In each region
    # transfer the more accurate correction to the other view only.
    def tiles(v):
        return F.adaptive_avg_pool2d(v, (16, 16))
    native = tiles(z-x)
    other = tiles((p-a).flip(-1))
    goal = tiles(y-x)
    with torch.no_grad():
        def distance(v):
            return (v-goal).abs().mean(1, keepdim=True)
        gain = ((distance(native)-distance(other))/.01).clamp(-1, 1)
    to_native = (native-other.detach()).abs()*gain.clamp_min(0)
    to_other = (other-native.detach()).abs()*(-gain).clamp_min(0)
    return paired, (to_native+to_other).mean(), gain.clamp_min(0).mean()


class AdaptiveAnchor(GridAnchor):
    """Limit anchor amplification for inputs close to the training distribution."""
    def __init__(self):
        super().__init__()
        width = self.palette.center.numel()
        self.register_buffer('whitener', torch.eye(width))
        self.register_buffer('bounds', torch.zeros(2))

    def distance(self, descriptor):
        f = (descriptor-self.palette.center)/self.palette.scale
        return torch.linalg.vector_norm(f @ self.whitener, dim=1)

    @torch.no_grad()
    def calibrate(self, descriptor):
        f = (descriptor-self.palette.center)/self.palette.scale
        cov = f.T @ f/(len(f)-1)
        # Regularize correlated quantiles and constant self-correlations.
        lower = torch.linalg.cholesky(cov+.25*torch.eye(f.shape[1]))
        self.whitener.copy_(torch.linalg.inv(lower).T)
        self.bounds.copy_(torch.quantile(self.distance(descriptor), torch.tensor([.50, .95])))

    def forward(self, x):
        descriptor = describe(x)
        restored = GridClip.forward(self, x, descriptor).clamp(0, 1)
        d = self.distance(descriptor)
        u = ((d-self.bounds[0])/(self.bounds[1]-self.bounds[0]).clamp_min(.01)).clamp(0, 1)
        strength = .12+.88*u.square()*(3-2*u)
        return restored+strength[:, None, None, None]*(self.adjusted(x, restored)-restored)


MODES = {'scale_clip': GridClip, 'scale_adapt': AdaptiveAnchor}


@torch.no_grad()
def evaluate(domain):
    from fit import load, measure, setup, write
    from pairs import ROOT, save
    root = ROOT/domain
    out = root/'scale_adapt'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    setup()
    torch.set_num_threads(2)
    net = AdaptiveAnchor().eval()
    ckpt = load(root/'scale_clip/best.pt')
    step = ckpt['step']
    state = net.state_dict()
    state.update(ckpt['net'])
    state['anchor'] = load(root/'anchor_rank/best.pt')['net']['anchor']
    net.load_state_dict(state)
    net.calibrate(load(root/'train_palette.pt')[0])
    write(dict(source='scale_clip', bounds=net.bounds.tolist(), step=step), out/'config.json')
    save(dict(net=net.state_dict(), step=step), out/'best.pt')
    write(dict(source='scale_clip', step=step, steps=step, device='cpu'), out/'progress.json')
    result = dict(step=step, **measure(net.to(memory_format=torch.channels_last),
                                     load(root/'test.pt')['images']))
    write(result, out/'test.json')
    print(domain, 'scale_adapt', result, flush=True)


if __name__ == '__main__':
    import sys
    evaluate(sys.argv[1])
