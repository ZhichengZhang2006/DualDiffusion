"""Gate gradient restoration by departure from the training diffusion paths."""
import os
import warnings

import torch

from bridge_path import BridgePath
from gradient_path import GradientPath
from palette import describe
from response_path import ResponsePath
from scene_clip import regions
from trajectory_patch import trajectory


class FlowPrior(BridgePath, GradientPath):
    def __init__(self):
        super().__init__()
        self.register_buffer('path_center', torch.zeros(94))
        self.register_buffer('path_scale', torch.ones(94))
        self.register_buffer('path_white', torch.eye(94))
        self.register_buffer('path_range', torch.zeros(2, 2))
        self._stream_key = None
        self._replay = None
        # Some virtual drivers leave CUDA unusable after a failed capture.
        # Only attempt replay on deployments with explicit graph support.
        self._disabled = os.getenv('DUAL_CUDA_GRAPH') != '1'

    def summary(self, desc, cells):
        path = trajectory(self.scene_head, desc, cells)
        std, mean = torch.std_mean(path, dim=1, unbiased=False)
        return torch.cat([mean, std], 1)

    def distances(self, desc, vectors):
        v = (vectors-self.path_center)/self.path_scale
        d = torch.linalg.vector_norm(v @ self.path_white, dim=1)
        return torch.stack([d, self.distance(desc)], 1)

    def gate(self, dist):
        low, high = self.path_range.unbind()
        a, b = ((dist-low)/(high-low).clamp_min(.001)).clamp(-1, 3).unbind(1)
        return .005+.995*torch.sigmoid(8*(.7*a+.3*b-.98))

    @torch.no_grad()
    def learn_prior(self, root):
        from fit import load
        def features(split):
            data = load(root/'scene_fit'/(split+'.pt'))
            desc = data['desc']
            return desc, torch.cat([self.summary(d, p) for d, p in
                                    zip(desc.split(64), data['patches'].split(64))])
        _, x = features('train')
        std, mean = torch.std_mean(x, dim=0, unbiased=False)
        self.path_center.copy_(mean)
        self.path_scale.copy_(std.clamp_min(.003))
        z = ((x-mean)/self.path_scale).double()
        eye = torch.eye(z.size(1), dtype=z.dtype)
        factor = torch.linalg.cholesky(z.T @ z/len(z)+.15*eye)
        self.path_white.copy_(torch.linalg.solve_triangular(factor, eye, upper=False).T)
        dist = self.distances(*features('val'))
        self.path_range.copy_(dist.quantile(torch.tensor([.50, .95]), dim=0))
        return dict(limits=self.path_range.tolist(), mean_gate=float(self.gate(dist).mean()))

    def directions_gradient(self, x):
        base = ResponsePath.forward(self, x).clamp(0, 1)
        desc = describe(x)
        vectors = self.summary(desc, regions(x))
        g = self.gate(self.distances(desc, vectors))[:, None, None, None]
        mid, fine, chroma = self.integrated_gradients(x, base)
        return base, (1.5*g*mid, g*fine, g*chroma)

    def _apply(self, fn, **kwargs):
        self._stream_key = self._replay = None
        return super()._apply(fn, **kwargs)

    def forward(self, x):
        if (not x.is_cuda or self.training or torch.is_grad_enabled() or
                torch.is_autocast_enabled() or self._disabled or x.dtype != torch.float32):
            return super().forward(x)
        # Single-stream deployment. Every replay consumes the new image and
        # returns independent storage. A shape or stream change starts over.
        current = torch.cuda.current_stream(x.device)
        key = (x.device, x.shape, current.cuda_stream, torch.is_inference_mode_enabled(),
               torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
        if key != self._stream_key:
            self._stream_key = key
            self._replay = None
            self._side = torch.cuda.Stream(device=x.device)
            self._seen = 0
        if self._seen < 3:
            self._seen += 1
            self._side.wait_stream(current)
            with torch.cuda.stream(self._side):
                out = super().forward(x)
            current.wait_stream(self._side)
            out.record_stream(current)
            return out
        if self._replay is None:
            try:
                static = x.contiguous().clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self._side):
                    output = super().forward(static)
                self._replay = graph, static, output
            except RuntimeError as exc:
                self._disabled = True
                warnings.warn(f'CUDA graph unavailable, using eager inference: {exc}')
                return super().forward(x)
        graph, static, output = self._replay
        static.copy_(x)
        graph.replay()
        return output.clone()
