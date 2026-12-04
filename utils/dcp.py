"""Dark Channel Prior (DCP) Atmospheric Light Estimation and Reconstruction.
Reference: He, Sun, Tang, "Single Image Haze Removal Using Dark Channel Prior", IEEE TPAMI 2011.
"""

import cv2
import numpy as np


def compute_dark_channel(img_rgb: np.ndarray, patch_size: int = 15) -> np.ndarray:
    """Compute the dark channel of an RGB image in [0, 1].

    J_dark(x) = min_{y in Omega(x)} (min_{c in {r,g,b}} I^c(y))
    """
    min_rgb = img_rgb.min(axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_channel = cv2.erode(min_rgb.astype(np.float32), kernel)
    return dark_channel


def estimate_atmospheric_light_dcp(
    img_rgb: np.ndarray,
    dark_channel: np.ndarray | None = None,
    patch_size: int = 15,
    top_percent: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate global atmospheric light A_DCP using the Dark Channel Prior.

    Steps:
      1. Compute dark channel J_dark.
      2. Pick top 0.1% brightest pixels in J_dark.
      3. Out of these candidate pixels, select the one with highest intensity in the hazy image.
      4. Use its RGB value as the global atmospheric light vector [A_R, A_G, A_B].

    Returns:
      A_dcp: (3,) float32 RGB atmospheric light
      dark_channel: (H, W) float32 dark channel
      candidate_indices: 1D array of flattened indices of the top candidates
    """
    if dark_channel is None:
        dark_channel = compute_dark_channel(img_rgb, patch_size=patch_size)

    num_top = max(1, int(top_percent * dark_channel.size))
    flat_dark = dark_channel.ravel()
    candidate_indices = np.argpartition(flat_dark, -num_top)[-num_top:]

    flat_rgb = img_rgb.reshape(-1, 3)
    intensities = flat_rgb[candidate_indices].sum(axis=1)
    best_candidate_idx = candidate_indices[np.argmax(intensities)]
    A_dcp = flat_rgb[best_candidate_idx].astype(np.float32)

    return A_dcp, dark_channel, candidate_indices


def reconstruct_physics(
    hazy_rgb: np.ndarray,
    airlight: np.ndarray,
    transmission: np.ndarray,
    t_min: float = 0.05,
) -> np.ndarray:
    """Physics-based image reconstruction:

        I_pred = (H - A * (1 - T)) / max(T, t_min)

    Supports both global airlight (shape (3,) or broadcastable) and
    pixelwise airlight map (shape (H, W, 3)).
    """
    T = np.clip(transmission, t_min, 1.0)
    if T.ndim == 2:
        T = T[..., None]

    if airlight.ndim == 1 and airlight.shape[0] == 3:
        A = airlight.reshape(1, 1, 3)
    else:
        A = airlight

    I_pred = (hazy_rgb - A * (1.0 - T)) / T
    return np.clip(I_pred, 0.0, 1.0).astype(np.float32)
