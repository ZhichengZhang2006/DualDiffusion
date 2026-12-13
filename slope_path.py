"""Retain the original regional diffusion head and one contrast correction."""
from current_path import CurrentPath
from field_clip import FieldClip
from region_diffusion import RegionHead
from trajectory_patch import TrajectoryPatch


class SlopePath(CurrentPath):
    def __init__(self):
        super().__init__()
        self.scene_head = RegionHead()
        del self.bridge, self.vote, self.level

    solve_field = FieldClip.solve_field
    restored = TrajectoryPatch.forward
