"""
Loads images that have been segmented and matches the segmented instances with DINO embeddings on the fly.
"""

import torch
from torch.utils.data import Dataset
from torch import Tensor
from PIL import Image
from pathlib import Path

from dino_reid.data import SAM3Segmentation
from dino_reid.immich_lib import ImmichHarness
from dino_reid.dino_lib import DinoV3FeatureExtractor

class InstancePatchDataset(Dataset):
    def __init__(
        self,
        immich: ImmichHarness,
        segmentations_dir: Path,
        batch_size: int
    ):
        self.immich = immich
        self.segmentations_dir = segmentations_dir
        self.batch_size = batch_size