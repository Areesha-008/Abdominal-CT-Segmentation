"""Part 2 dataset: Synapse slices plus optional Gabor/LBP maps for fusion."""
import numpy as np
import torch

from .dataset import ORGANS, VolumeDataset, resize_image, resize_label
from .dataset import SliceDataset as _SliceDataset
from .features import extract_features

__all__ = ["ORGANS", "SliceDataset", "VolumeDataset", "resize_image", "resize_label"]


class SliceDataset(_SliceDataset):
    def __init__(self, data_root, list_dir, split, img_size, limit=None, preprocess=None, feature=None):
        super().__init__(data_root, list_dir, split, img_size, limit=limit, preprocess=preprocess)
        self.feature = None if feature in (None, "none") else feature

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        if self.feature:
            img = sample["image"]
            plane = img[0].numpy() if torch.is_tensor(img) else np.asarray(img)[0]
            sample["extra"] = torch.from_numpy(extract_features(plane, self.feature))
        return sample
