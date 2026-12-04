"""Synthetic Haze Generation Pipeline for Training and Controlled Scientific Validation.
Follows the Atmospheric Light Scattering (ALS) model:
    H(x) = I_GT(x) * T(x) + A_GT(x) * (1 - T(x))
where T(x) = exp(-beta * d(x)).
"""

import numpy as np
import torch
from torch.utils.data import Dataset


def generate_airlight_field(
    height: int,
    width: int,
    mode: str = "global_local",
    base_color: tuple[float, float, float] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate physically plausible atmospheric-light target.

    Args:
        height, width: spatial dimensions
        mode: 'global' (single RGB broadcast) or 'global_local' (global RGB + smooth spatial variation)
        base_color: optional RGB color in [0.7, 1.0]^3; if None, sampled randomly
        rng: NumPy random generator

    Returns:
        A_map: (H, W, 3) atmospheric light map in [0, 1]
        A_global: (3,) global baseline RGB vector
    """
    if rng is None:
        rng = np.random.default_rng()

    if base_color is None:
        # Realistic airlight is typically high intensity with subtle atmospheric tint (white, bluish, or warm)
        base_val = rng.uniform(0.75, 0.98)
        color_bias = rng.uniform(-0.06, 0.06, size=3)
        base_color = np.clip(base_val + color_bias, 0.65, 1.0).astype(np.float32)
    else:
        base_color = np.array(base_color, dtype=np.float32)

    if mode == "global":
        A_map = np.ones((height, width, 3), dtype=np.float32) * base_color
        return A_map, base_color

    # Global-Local mode:
    # 1. Linear directional illumination gradient (solar angle)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(angle) * (xx / width - 0.5) + np.sin(angle) * (yy / height - 0.5)) * rng.uniform(0.05, 0.15)

    # 2. Smooth low-frequency variation (e.g. atmospheric density / fog cloud fluctuation)
    small_h, small_w = max(4, height // 32), max(4, width // 32)
    rand_grid = rng.standard_normal((small_h, small_w, 3)).astype(np.float32) * 0.05
    import cv2
    smooth_rand = cv2.resize(rand_grid, (width, height), interpolation=cv2.INTER_CUBIC)

    # Combined local variation delta_A
    delta_A = grad[..., None] + smooth_rand
    A_map = np.clip(base_color + delta_A, 0.5, 1.0).astype(np.float32)

    return A_map, base_color


def synthesize_hazy_image(
    clean_rgb: np.ndarray,
    depth: np.ndarray,
    beta: float = 1.0,
    airlight_mode: str = "global_local",
    base_airlight: tuple[float, float, float] | None = None,
    t_min: float = 0.05,
    t_max: float = 0.98,
    rng: np.random.Generator | None = None,
) -> dict:
    """Synthesize a hazy image from clean RGB and scene depth using the ALS equation.

    Returns dict containing:
      'H': (H, W, 3) hazy image
      'I_clean': (H, W, 3) clean ground truth image
      'T': (H, W) transmission map
      'd': (H, W) depth map in [0, 1]
      'A_map': (H, W, 3) ground truth atmospheric light map
      'A_global': (3,) ground truth global atmospheric light
      'beta': float scattering coefficient
    """
    h, w = clean_rgb.shape[:2]
    # Compute transmission map: T = exp(-beta * d)
    T = np.clip(np.exp(-beta * depth), t_min, t_max).astype(np.float32)

    # Generate atmospheric light map
    A_map, A_global = generate_airlight_field(h, w, mode=airlight_mode, base_color=base_airlight, rng=rng)

    # Koschmieder ALS equation: H = I * T + A * (1 - T)
    T3 = T[..., None]
    H = clean_rgb * T3 + A_map * (1.0 - T3)
    H = np.clip(H, 0.0, 1.0).astype(np.float32)

    return {
        "H": H,
        "I_clean": clean_rgb.astype(np.float32),
        "T": T,
        "d": depth.astype(np.float32),
        "A_map": A_map,
        "A_global": A_global,
        "beta": float(beta),
    }


class SyntheticHazeDataset(Dataset):
    """PyTorch Dataset that synthesizes realistic hazy images on-the-fly from clean image/depth pairs."""

    def __init__(
        self,
        clean_images: list[np.ndarray],
        depth_maps: list[np.ndarray],
        beta_range: tuple[float, float] = (0.6, 2.5),
        airlight_mode: str = "global_local",
        crop_size: tuple[int, int] | None = (256, 256),
        augment: bool = True,
        seed: int = 42,
    ):
        self.clean_images = clean_images
        self.depth_maps = depth_maps
        self.beta_range = beta_range
        self.airlight_mode = airlight_mode
        self.crop_size = crop_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.clean_images)

    def __getitem__(self, idx: int) -> dict:
        clean = self.clean_images[idx]
        depth = self.depth_maps[idx]
        h, w = clean.shape[:2]

        # Augmentation: Random crop
        if self.crop_size is not None and (h > self.crop_size[0] or w > self.crop_size[1]):
            ch, cw = self.crop_size
            top = self.rng.integers(0, max(1, h - ch + 1))
            left = self.rng.integers(0, max(1, w - cw + 1))
            clean = clean[top : top + ch, left : left + cw]
            depth = depth[top : top + ch, left : left + cw]

        # Augmentation: Random horizontal flip
        if self.augment and self.rng.random() > 0.5:
            clean = np.ascontiguousarray(clean[:, ::-1])
            depth = np.ascontiguousarray(depth[:, ::-1])

        # Random beta
        beta = float(self.rng.uniform(self.beta_range[0], self.beta_range[1]))

        # Synthesize haze
        sample = synthesize_hazy_image(
            clean, depth, beta=beta, airlight_mode=self.airlight_mode, rng=self.rng
        )

        # Convert to PyTorch tensors [C, H, W]
        t_H = torch.from_numpy(sample["H"]).permute(2, 0, 1).float()
        t_I = torch.from_numpy(sample["I_clean"]).permute(2, 0, 1).float()
        t_T = torch.from_numpy(sample["T"]).unsqueeze(0).float()
        t_A_map = torch.from_numpy(sample["A_map"]).permute(2, 0, 1).float()
        t_A_global = torch.from_numpy(sample["A_global"]).float()

        return {
            "hazy": t_H,
            "clean": t_I,
            "transmission": t_T,
            "airlight_map": t_A_map,
            "airlight_global": t_A_global,
            "beta": beta,
        }
