"""Random noise for noisy training (objective 3 and the train-noisy/test-clean cell).

Training uses a SPECTRUM of strengths; testing uses the 3 fixed levels of the
frozen catalogue in noise.py (DECISIONS F3).

For every training image:
  - with probability 1 - p the image stays clean;
  - otherwise ONE noise type is chosen uniformly from the 6 types, and ONE
    strength t ~ Uniform(0, 1) sets all of that type's parameters, by linear
    interpolation from the catalogue's mild level (t = 0) to its severe level (t = 1).

The endpoints are the frozen mild and severe parameters themselves, so training
never goes weaker than mild or stronger than severe. `check_endpoints()` confirms
that t = 0 and t = 1 reproduce the catalogue's mild and severe images exactly.

Interpolation details:
  - counts (shadows 1-3, stains 2-7) are drawn so every whole number in the range
    is equally likely, rising with t;
  - bright uses gamma = 1 / k with k interpolated like dark's gamma (1.5 -> 3.0),
    so bright and dark are mirror images, as in the catalogue.
"""
import albumentations as A
import numpy as np

from noise import NOISE_TYPES, SoftShadows, Stains, _exposure, build_noise

# Mild (t = 0) and severe (t = 1) parameters, copied from noise.NOISE_CATALOGUE.
# check_endpoints() verifies they still match the frozen catalogue.
ENDPOINTS = {
    "shadow": {"num": (1, 3), "size_lo": (0.4, 0.5), "size_hi": (0.6, 0.8),
               "darkness": (0.30, 0.60)},
    "stain":  {"num": (2, 7), "radius_lo": (0.06, 0.10), "radius_hi": (0.10, 0.18),
               "darkness": (0.35, 0.65)},
    "grain":  {"std": (0.04, 0.15)},
    "blur":   {"sigma": (1.0, 3.5)},
    "dark":   {"gamma": (1.5, 3.0)},
    "bright": {"k": (1.5, 3.0)},   # gamma = 1 / k
}


def _lerp(pair, t):
    lo, hi = pair
    return lo + t * (hi - lo)


def _count(pair, t):
    """Whole number from lo to hi, each equally likely when t ~ Uniform(0, 1)."""
    lo, hi = pair
    return min(hi, int(lo + t * (hi - lo + 1)))


def build_train_noise(noise_type, t):
    """The noise transform for one type at strength t in [0, 1] (0 = mild, 1 = severe)."""
    e = ENDPOINTS[noise_type]
    if noise_type == "shadow":
        return SoftShadows(num_shadows=_count(e["num"], t),
                           size_range=(_lerp(e["size_lo"], t), _lerp(e["size_hi"], t)),
                           darkness=_lerp(e["darkness"], t))
    if noise_type == "stain":
        return Stains(num_stains=_count(e["num"], t),
                      radius_range=(_lerp(e["radius_lo"], t), _lerp(e["radius_hi"], t)),
                      darkness=_lerp(e["darkness"], t))
    if noise_type == "grain":
        s = _lerp(e["std"], t)
        return A.GaussNoise(std_range=(s, s), p=1.0)
    if noise_type == "blur":
        s = _lerp(e["sigma"], t)
        return A.GaussianBlur(blur_limit=0, sigma_limit=(s, s), p=1.0)
    if noise_type == "dark":
        return _exposure(gamma=_lerp(e["gamma"], t))
    if noise_type == "bright":
        return _exposure(gamma=1 / _lerp(e["k"], t))
    raise ValueError(f"Unknown noise '{noise_type}'")


class TrainNoise:
    """Applies random training noise to an RGB uint8 image (image only, never the mask).

    Has its own random generator; seed it per DataLoader worker with set_seed(),
    so runs are reproducible and workers do not repeat each other.
    """

    def __init__(self, p=0.5, types=NOISE_TYPES, seed=0):
        self.p = p
        self.types = tuple(types)
        self.set_seed(seed)

    def set_seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def sample(self):
        """Returns (noise_type, t), or None for a clean image."""
        if self.rng.random() >= self.p:
            return None
        noise_type = self.types[self.rng.integers(len(self.types))]
        return noise_type, float(self.rng.random())

    def __call__(self, image):
        choice = self.sample()
        if choice is None:
            return image
        noise_type, t = choice
        seed = int(self.rng.integers(2**31))  # placement of shadows, stains, grain
        pipeline = A.Compose([build_train_noise(noise_type, t)], seed=seed)
        return pipeline(image=image)["image"]

    def describe(self):
        """For config.json."""
        return {"p": self.p, "types": list(self.types),
                "strength": "t ~ U(0,1), linear from mild (t=0) to severe (t=1)",
                "endpoints": ENDPOINTS}


def check_endpoints(image, seed=123):
    """Confirms t = 0 / t = 1 give exactly the catalogue's mild / severe images."""
    for noise_type in NOISE_TYPES:
        for t, severity in ((0.0, "mild"), (1.0, "severe")):
            ours = A.Compose([build_train_noise(noise_type, t)], seed=seed)(image=image)["image"]
            ref = build_noise(noise_type, severity, seed=seed)(image=image)["image"]
            if not np.array_equal(ours, ref):
                raise AssertionError(f"{noise_type} t={t} does not match catalogue {severity}")
    return True
