"""Full-reference metrics used in dehazing benchmark evaluation:
  - PSNR (Peak Signal-to-Noise Ratio) [dB, higher is better]
  - SSIM (Structural Similarity Index) [higher is better]
  - VSI (Visual Saliency-induced Index) [higher is better]
  - DISTS (Deep Image Structure and Texture Similarity) [lower is better]
"""

import numpy as np
import torch


def psnr(pred: np.ndarray, gt: np.ndarray, data_range: float = 1.0) -> float:
    """Compute Peak Signal-to-Noise Ratio (PSNR) in decibels."""
    pred_c = np.clip(pred, 0, data_range).astype(np.float64)
    gt_c = np.clip(gt, 0, data_range).astype(np.float64)
    mse = float(np.mean((pred_c - gt_c) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range**2) / mse))


def ssim(pred: np.ndarray, gt: np.ndarray, data_range: float = 1.0) -> float:
    """Compute Structural Similarity Index (SSIM)."""
    from skimage.metrics import structural_similarity

    pred_c = np.clip(pred, 0, data_range).astype(np.float32)
    gt_c = np.clip(gt, 0, data_range).astype(np.float32)
    return float(structural_similarity(gt_c, pred_c, channel_axis=2, data_range=data_range))


def _to_tensor(img: np.ndarray, device: str = "cpu") -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(np.clip(img, 0, 1))).permute(2, 0, 1)[None].float()
    return t.to(device)


class MetricSuite:
    """Evaluation suite for PSNR, SSIM, VSI, and DISTS."""

    def __init__(self, device: str | None = None, metrics=("PSNR", "SSIM", "VSI", "DISTS")):
        self.metrics = tuple(metrics)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.status = {m: "ok" for m in self.metrics}
        self._dists_model = None

    def _vsi(self, pred: np.ndarray, gt: np.ndarray) -> float:
        try:
            import piq

            t_pred = _to_tensor(pred, self.device)
            t_gt = _to_tensor(gt, self.device)
            return float(piq.vsi(t_pred, t_gt, data_range=1.0).item())
        except Exception as e:
            self.status["VSI"] = f"unavailable: {e}"
            return float("nan")

    def _dists(self, pred: np.ndarray, gt: np.ndarray) -> float:
        try:
            if self._dists_model is None:
                import piq

                self._dists_model = piq.DISTS().to(self.device).eval()
            t_pred = _to_tensor(pred, self.device)
            t_gt = _to_tensor(gt, self.device)
            with torch.no_grad():
                val = self._dists_model(t_pred, t_gt)
            return float(val.mean().item())
        except Exception as e:
            self.status["DISTS"] = f"unavailable: {e}"
            return float("nan")

    def compute(self, pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
        """Compute all available metrics between prediction and ground truth."""
        if pred.shape != gt.shape:
            raise ValueError(f"Shape mismatch: {pred.shape} vs {gt.shape}")

        results = {}
        for m in self.metrics:
            if m == "PSNR":
                results[m] = psnr(pred, gt)
            elif m == "SSIM":
                results[m] = ssim(pred, gt)
            elif m == "VSI":
                results[m] = self._vsi(pred, gt)
            elif m == "DISTS":
                results[m] = self._dists(pred, gt)
        return results
