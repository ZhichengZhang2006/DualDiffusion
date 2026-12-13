"""Share one paired-error budget across contrast and gradient reconstruction."""
import torch

from gradient_path import GradientPath
from palette import describe
from scene_clip import regions


class BalancePath(GradientPath):
    def directions_gradient(self, x):
        decoded, parts = self.directions(x)
        base = (decoded+self.trust[0]*parts[0]+self.trust[1]*parts[1]).clamp(0, 1)
        z = self.normalized(self.evidence(describe(x), regions(x)))
        response = torch.sigmoid(5*(z @ self.slope-self.threshold))
        uncertainty = .25*z[:, 0]+.65*z[:, 1]+.10*z[:, 2]
        atypical = torch.sigmoid(6*(uncertainty-.85))
        # Estimate both proposals before applying either one. A scene that
        # lacks contrast can also have weak gradients for the same reason.
        exposure = sum(w*d for w, d in zip(self.strengths.unbind(), parts[2:]))
        exposure = exposure*(response*(.24+.76*atypical))[:, None, None, None]
        mid, fine, colour = self.integrated_gradients(x, base)
        support = (.02+.98*atypical)[:, None, None, None]
        return base, (exposure, support*(mid+.12*fine), support*colour)
