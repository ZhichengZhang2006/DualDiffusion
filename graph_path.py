"""Exchange regional state inside both CLIP-conditioned diffusion rotations."""
import torch
from torch import nn

from radiance_path import RadiancePath
from region_diffusion import RegionHead


class GraphVelocity(RegionHead):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(16, 6, bias=False)
        self.message = nn.Linear(15, 24, bias=False)
        nn.init.zeros_(self.message.weight)

    def predict(self, cond, z, a, b):
        # Non-local ties depend on the current denoising estimate as well
        # as observed colour. Early noisy states rely on the image alone.
        rgb = cond[..., 16:19]
        local = self.embedding(cond[..., :16])
        key = torch.cat([local, 1.5*rgb, a*z], 2)
        sq = key.square().sum(-1, keepdim=True)
        affinity = (2*(key @ key.transpose(1, 2))-sq-sq.transpose(1, 2)).softmax(-1)
        values = torch.cat([local, rgb, z], 2)
        relative = affinity @ values-values
        message = torch.cat([relative, z-z.mean(1, keepdim=True)], 2)
        info = torch.cat([z.mean(1, keepdim=True), a, b], 2)
        features = torch.cat([cond, z, info.expand(-1, 64, -1)], 2)
        state = self.velocity[0](features)+self.message(message)
        return self.velocity[2](self.velocity[1](state))


class GraphPath(RadiancePath):
    def __init__(self):
        super().__init__()
        self.scene_head = GraphVelocity()
