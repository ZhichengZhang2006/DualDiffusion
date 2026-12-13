"""Fit a steep, zero-floor response with a bound on losses in difficult images."""
import torch
from veil_path import VeilPath


class TailPath(VeilPath):
    def __init__(self):
        super().__init__()
        self.register_buffer('sharpness', torch.ones(1))

    def gate(self, score):
        return torch.sigmoid(self.sharpness*(score-self.water_cut))
