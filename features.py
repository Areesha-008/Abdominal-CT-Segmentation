"""Dense handcrafted maps for hybrid fusion (Gabor, LBP).

Each extractor returns float32 (C, H, W) aligned with the CT slice.
"""
import cv2
import numpy as np

_GABOR_KERNELS = None


def _gabor_kernels():
    global _GABOR_KERNELS
    if _GABOR_KERNELS is None:
        _GABOR_KERNELS = []
        for sigma in (2.0, 4.0):
            for theta_deg in (0.0, 45.0, 90.0, 135.0):
                k = cv2.getGaborKernel(
                    (9, 9),
                    sigma,
                    np.deg2rad(theta_deg),
                    8.0,
                    0.5,
                    0,
                    ktype=cv2.CV_32F,
                )
                _GABOR_KERNELS.append(k)
    return _GABOR_KERNELS


def gabor_maps(image):
    """8-channel Gabor bank (2 scales x 4 orientations). image: (H, W) in [0, 1]."""
    img = image.astype(np.float32)
    chans = []
    for k in _gabor_kernels():
        resp = cv2.filter2D(img, cv2.CV_32F, k)
        m, s = float(resp.mean()), float(resp.std()) + 1e-6
        chans.append((resp - m) / s)
    return np.stack(chans, axis=0).astype(np.float32)


def lbp_map(image):
    """1-channel 8-neighbour LBP, scaled to [0, 1]. image: (H, W) in [0, 1]."""
    u8 = (np.clip(image, 0, 1) * 255.0).astype(np.uint8)
    codes = np.zeros(u8.shape, dtype=np.float32)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for i, (dy, dx) in enumerate(offsets):
        shifted = np.roll(np.roll(u8, dy, axis=0), dx, axis=1)
        codes += ((shifted >= u8).astype(np.float32) * (1 << i))
    return (codes / 255.0).astype(np.float32)[None]


def extract_features(image, name):
    if name == "gabor":
        return gabor_maps(image)
    if name == "lbp":
        return lbp_map(image)
    raise ValueError(f"unknown feature {name!r}")


def extra_channels(name):
    if name in (None, "none"):
        return 0
    if name == "gabor":
        return 8
    if name == "lbp":
        return 1
    raise ValueError(f"unknown feature {name!r}")
