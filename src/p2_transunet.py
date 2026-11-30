"""TransUNet (R50-ViT-B/16) + optional handcrafted-feature fusion (HOG or edge maps).

feature = "none"  -> Run 1: plain TransUNet
feature = "hog"   -> Run 2: TransUNet + HOG fusion
feature = "edge"  -> Run 3: TransUNet + Sobel/Canny edge fusion
Needs the folder transunet/ (3 files from github.com/Beckschen/TransUNet) and weights/R50+ViT-B_16.npz
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.feature import hog


# ---------------- handcrafted features (input: HxW float32 in [0,1], already 384x384) ----------------
def hog_map(img):
    """HOG, 8x8 cells, 9 orientations -> (9, 48, 48) for a 384x384 slice."""
    h = hog(img, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(1, 1), feature_vector=False)
    h = h.reshape(h.shape[0], h.shape[1], 9).transpose(2, 0, 1)
    return (h / (h.max() + 1e-8)).astype(np.float32)


def edge_maps(img):
    """Sobel gradient magnitude + Canny edges -> (2, 384, 384)."""
    f = img.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    mag = mag / (mag.max() + 1e-8)
    canny = cv2.Canny(np.clip(f * 255, 0, 255).astype(np.uint8), 50, 150) / 255.0
    return np.stack([mag, canny]).astype(np.float32)


FEATURES = {"none": (None, 0), "hog": (hog_map, 9), "edge": (edge_maps, 2)}


class WithFeatures(torch.utils.data.Dataset):
    """Wraps SliceDataset: adds batch['hc'] computed on the final (augmented, resized) image."""

    def __init__(self, base, feat_fn):
        self.base, self.fn = base, feat_fn

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        s = self.base[i]
        if self.fn is not None:
            img = s["image"]                                   # tensor (train) or ndarray (val)
            img = img.numpy() if torch.is_tensor(img) else np.asarray(img)
            s["hc"] = torch.from_numpy(self.fn(img[0].astype(np.float32)))
        return s


# ---------------- fusion ----------------
class HCFusion(nn.Module):
    """Encode handcrafted maps with a small CNN, align to the deep feature size,
    concatenate, project (1x1 conv), gate, and add residually to the deep features."""

    def __init__(self, hc_in, deep_ch, hc_ch=64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(hc_in, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(True),
            nn.Conv2d(32, hc_ch, 3, padding=1), nn.GroupNorm(8, hc_ch), nn.ReLU(True))
        self.proj = nn.Conv2d(deep_ch + hc_ch, deep_ch, 1)
        self.gate = nn.Sequential(nn.Conv2d(deep_ch + hc_ch, deep_ch, 1), nn.Sigmoid())

    def forward(self, deep, hc):
        hc = F.interpolate(self.enc(hc), size=deep.shape[-2:], mode="bilinear", align_corners=False)
        cat = torch.cat([deep, hc], 1)
        return deep + self.gate(cat) * self.proj(cat)


# ---------------- model ----------------
def build_transunet(num_classes=9, img_size=384, weights="weights/R50+ViT-B_16.npz"):
    from transunet.vit_seg_modeling import VisionTransformer, CONFIGS
    cfg = CONFIGS["R50-ViT-B_16"]
    cfg.n_classes, cfg.n_skip = num_classes, 3
    cfg.patches.grid = (img_size // 16, img_size // 16)  # 24 x 24 tokens at 384
    net = VisionTransformer(cfg, img_size=img_size, num_classes=num_classes)
    net.load_from(weights=np.load(weights))
    return net


class TransUNetHybrid(nn.Module):
    def __init__(self, feature="none", num_classes=9, img_size=384, weights="weights/R50+ViT-B_16.npz"):
        super().__init__()
        self.net = build_transunet(num_classes, img_size, weights)
        self.fn, hc_in = FEATURES[feature]
        self.fuse, self._hc = None, None
        if hc_in:
            self.fuse = HCFusion(hc_in, deep_ch=512)
            # decoder.conv_more output: (B, 512, 24, 24), the bottleneck before the up-sampling blocks
            self.net.decoder.conv_more.register_forward_hook(lambda m, i, o: self.fuse(o, self._hc))

    def forward(self, x, hc=None):
        self._hc = hc
        return self.net(x)  # logits (B, num_classes, H, W)
