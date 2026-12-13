"""Synthetic real-world noise for robustness experiments.

Every noise is IMAGE-ONLY: the crack mask is never changed, because noise does
not move the cracks. Each type has three fixed severity levels whose parameters
are written down here (they become the methodology table in the report).

FROZEN 14 Dec 2026 (DECISIONS E5, E8): do not change these parameters. Every
noisy result (both models, all objectives) uses them; changing them would
invalidate the test results already produced.

Usage:
    t = build_noise("shadow", "medium", seed=noise_seed(idx, "shadow", "medium"))
    noisy = t(image=image)["image"]
"""
import zlib

import albumentations as A
import cv2
import numpy as np

SEVERITIES = ("mild", "medium", "severe")


class Stains(A.ImageOnlyTransform):
    """Dark, irregular, soft-edged blobs: oil spots and surface stains.

    Albumentations has no built-in stain transform. Each stain is a cluster of
    overlapping random ellipses with a blurred edge, darkened with a slight
    brown tint. Stains can resemble cracks, which is what makes them a useful test.

    Args:
        num_stains: number of stains per image.
        radius_range: stain radius as a fraction of the shorter image side.
        darkness: 0 = invisible, 1 = black at the stain centre.
    """

    def __init__(self, num_stains=3, radius_range=(0.06, 0.12), darkness=0.5, p=1.0):
        super().__init__(p=p)
        self.num_stains = num_stains
        self.radius_range = radius_range
        self.darkness = darkness

    def get_params_dependent_on_data(self, params, data):
        h, w = params["shape"][:2]
        rng = self.random_generator  # seeded by Albumentations, so reproducible
        alpha = np.zeros((h, w), np.float32)
        short = min(h, w)

        for _ in range(self.num_stains):
            r = rng.uniform(*self.radius_range) * short
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            # A cluster of 3-6 ellipses around the centre gives an irregular outline
            for _ in range(rng.integers(3, 7)):
                ox, oy = rng.normal(0, r * 0.4, size=2)
                axes = (int(r * rng.uniform(0.4, 0.9)), int(r * rng.uniform(0.3, 0.8)))
                cv2.ellipse(
                    alpha, (int(cx + ox), int(cy + oy)), axes,
                    rng.uniform(0, 180), 0, 360, 1.0, -1,
                )

        # Soft edges, scaled to the stain size
        k = int(short * self.radius_range[0] * 0.6) | 1  # odd kernel size
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)
        return {"alpha": np.clip(alpha, 0, 1)}

    def apply(self, img, alpha=None, **params):
        # Darken, slightly more in green/blue so stains look brownish, not grey
        tint = np.array([1.0, 1.08, 1.15], np.float32) * self.darkness
        factor = 1.0 - alpha[..., None] * np.clip(tint, 0, 1)
        return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ("num_stains", "radius_range", "darkness")


class SoftShadows(A.ImageOnlyTransform):
    """Cast shadows (trees, poles, vehicles, buildings) with soft edges.

    Albumentations' RandomShadow draws hard-edged polygons that look like
    glitches, so this draws large random polygons, blurs their edges (the
    penumbra of a real shadow) and darkens with a slight blue tint (shadows are
    lit by blue skylight). Overlapping shadows do not get darker: real shadows
    from the same sun do not stack.

    Args:
        num_shadows: number of shadow shapes.
        size_range: shadow size as a fraction of the image diagonal.
        darkness: 0 = invisible, 1 = black inside the shadow.
    """

    def __init__(self, num_shadows=1, size_range=(0.3, 0.5), darkness=0.4, p=1.0):
        super().__init__(p=p)
        self.num_shadows = num_shadows
        self.size_range = size_range
        self.darkness = darkness

    def get_params_dependent_on_data(self, params, data):
        h, w = params["shape"][:2]
        rng = self.random_generator
        diag = float(np.hypot(h, w))
        alpha = np.zeros((h, w), np.float32)

        for _ in range(self.num_shadows):
            layer = np.zeros((h, w), np.float32)
            radius = rng.uniform(*self.size_range) * diag / 2
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            n = int(rng.integers(5, 9))
            angles = np.sort(rng.uniform(0, 2 * np.pi, n))
            radii = radius * rng.uniform(0.5, 1.0, n)
            pts = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], 1)
            cv2.fillPoly(layer, [pts.astype(np.int32)], 1.0)
            alpha = np.maximum(alpha, layer)

        k = int(min(h, w) * 0.08) | 1  # soft penumbra, odd kernel size
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)
        return {"alpha": np.clip(alpha, 0, 1)}

    def apply(self, img, alpha=None, **params):
        # Darken red most and blue least, so shadows look slightly blue
        tint = np.array([1.1, 1.0, 0.85], np.float32) * self.darkness
        factor = 1.0 - alpha[..., None] * np.clip(tint, 0, 1)
        return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ("num_shadows", "size_range", "darkness")


def _exposure(gamma):
    """Exposure change by a fixed gamma: out = 255 * (in / 255) ** gamma.

    gamma > 1 darkens (under-exposure, dusk, overcast); gamma < 1 brightens
    (over-exposure, glare). Gamma changes brightness without clipping the whole
    image to black or white, so the scene stays plausible.

    Albumentations' contrast reduction (RandomBrightnessContrast with negative
    contrast) is deliberately NOT used: it scales pixels towards zero, so it
    darkens the image rather than flattening it (-0.3 contrast = 30% darker).
    """
    g = int(round(gamma * 100))  # Albumentations takes gamma x 100
    return A.RandomGamma(gamma_limit=(g, g), p=1.0)


# One builder per noise type and severity. Ranges are pinned to single values
# (e.g. (0.08, 0.08)) so a severity is a fixed strength; only placement
# (where a shadow or stain falls) is random, and that is seeded.
NOISE_CATALOGUE = {
    "shadow": {   # cast shadows from trees, poles, vehicles (custom, soft-edged)
        "mild":   lambda: SoftShadows(num_shadows=1, size_range=(0.4, 0.6), darkness=0.30),
        "medium": lambda: SoftShadows(num_shadows=2, size_range=(0.4, 0.7), darkness=0.45),
        "severe": lambda: SoftShadows(num_shadows=3, size_range=(0.5, 0.8), darkness=0.60),
    },
    "stain": {    # oil spots and surface stains (custom)
        "mild":   lambda: Stains(num_stains=2, radius_range=(0.06, 0.10), darkness=0.35),
        "medium": lambda: Stains(num_stains=4, radius_range=(0.08, 0.14), darkness=0.50),
        "severe": lambda: Stains(num_stains=7, radius_range=(0.10, 0.18), darkness=0.65),
    },
    "grain": {    # camera sensor noise; std as a fraction of the max pixel value
        "mild":   lambda: A.GaussNoise(std_range=(0.04, 0.04), p=1.0),
        "medium": lambda: A.GaussNoise(std_range=(0.08, 0.08), p=1.0),
        "severe": lambda: A.GaussNoise(std_range=(0.15, 0.15), p=1.0),
    },
    "blur": {     # out-of-focus camera
        "mild":   lambda: A.GaussianBlur(blur_limit=0, sigma_limit=(1.0, 1.0), p=1.0),
        "medium": lambda: A.GaussianBlur(blur_limit=0, sigma_limit=(2.0, 2.0), p=1.0),
        "severe": lambda: A.GaussianBlur(blur_limit=0, sigma_limit=(3.5, 3.5), p=1.0),
    },
    "dark": {     # under-exposure: dusk, overcast, poor lighting
        "mild":   lambda: _exposure(gamma=1.5),
        "medium": lambda: _exposure(gamma=2.2),
        "severe": lambda: _exposure(gamma=3.0),
    },
    "bright": {   # over-exposure: strong sun, glare (gamma = 1 / dark's gamma)
        "mild":   lambda: _exposure(gamma=1 / 1.5),
        "medium": lambda: _exposure(gamma=1 / 2.2),
        "severe": lambda: _exposure(gamma=1 / 3.0),
    },
}

NOISE_TYPES = tuple(NOISE_CATALOGUE)


def build_noise(noise_type, severity, seed=None):
    """Returns an image-only Albumentations pipeline for one noise condition."""
    if noise_type not in NOISE_CATALOGUE:
        raise ValueError(f"Unknown noise '{noise_type}'. Choose from {NOISE_TYPES}")
    if severity not in SEVERITIES:
        raise ValueError(f"Unknown severity '{severity}'. Choose from {SEVERITIES}")
    return A.Compose([NOISE_CATALOGUE[noise_type][severity]()], seed=seed)


def noise_seed(index, noise_type, severity, base_seed=0):
    """Stable seed for one image under one noise condition.

    Gives every model exactly the same corrupted version of test image `index`.
    Uses crc32, not Python's hash(), which changes between interpreter runs.
    """
    key = f"{base_seed}:{index}:{noise_type}:{severity}".encode()
    return zlib.crc32(key)
