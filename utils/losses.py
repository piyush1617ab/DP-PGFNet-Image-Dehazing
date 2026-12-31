"""Comprehensive Physics-Guided Loss Functions for Dehazing.
Includes:
  1. L_airlight: Direct supervision on airlight map
  2. L_reconstruction: Physics-based reconstruction loss with low-T weighting
  3. L_SSIM: Structural similarity loss
  4. L_perceptual: VGG-based feature perceptual loss
  5. L_smoothness: Edge-aware smoothness on predicted airlight
  6. L_local_residual: L2 regularizer on local residual delta_z
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


def ssim_loss_fn(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Differentiable SSIM loss: 1.0 - SSIM(pred, target)."""
    C1 = 0.01**2
    C2 = 0.03**2

    # Create 1D Gaussian kernel
    coords = torch.arange(window_size, dtype=torch.float32, device=pred.device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * 1.5**2))
    g = g / g.sum()
    kernel_2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)  # [1, 1, K, K]
    kernel = kernel_2d.repeat(pred.shape[1], 1, 1, 1)

    pad = window_size // 2
    mu1 = F.conv2d(pred, kernel, padding=pad, groups=pred.shape[1])
    mu2 = F.conv2d(target, kernel, padding=pad, groups=pred.shape[1])

    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, kernel, padding=pad, groups=pred.shape[1]) - mu1_sq
    sigma2_sq = F.conv2d(target * target, kernel, padding=pad, groups=pred.shape[1]) - mu2_sq
    sigma12 = F.conv2d(pred * target, kernel, padding=pad, groups=pred.shape[1]) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return 1.0 - ssim_map.mean()


class VGGPerceptualLoss(nn.Module):
    """VGG-16 based feature perceptual loss."""

    def __init__(self, device: str = "cpu"):
        super().__init__()
        try:
            vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features.to(device).eval()
            self.slice1 = nn.Sequential(*[vgg[x] for x in range(4)]).eval()   # relu1_2
            self.slice2 = nn.Sequential(*[vgg[x] for x in range(4, 9)]).eval() # relu2_2
            self.slice3 = nn.Sequential(*[vgg[x] for x in range(9, 16)]).eval()# relu3_3
            for p in self.parameters():
                p.requires_grad = False
            self.available = True
        except Exception:
            self.available = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self.available:
            return torch.tensor(0.0, device=pred.device)
        p = (pred - self.mean) / self.std
        t = (target - self.mean) / self.std

        p1, t1 = self.slice1(p), self.slice1(t)
        p2, t2 = self.slice2(p1), self.slice2(t1)
        p3, t3 = self.slice3(p2), self.slice3(t2)

        loss = F.l1_loss(p1, t1) + F.l1_loss(p2, t2) + F.l1_loss(p3, t3)
        return loss


def edge_aware_smoothness_loss(airlight_map: torch.Tensor, img_rgb: torch.Tensor) -> torch.Tensor:
    """Edge-aware smoothness loss: airlight gradients weighted by inverse image edges."""
    grad_a_x = torch.abs(airlight_map[:, :, :, :-1] - airlight_map[:, :, :, 1:])
    grad_a_y = torch.abs(airlight_map[:, :, :-1, :] - airlight_map[:, :, 1:, :])

    grad_i_x = torch.mean(torch.abs(img_rgb[:, :, :, :-1] - img_rgb[:, :, :, 1:]), dim=1, keepdim=True)
    grad_i_y = torch.mean(torch.abs(img_rgb[:, :, :-1, :] - img_rgb[:, :, 1:, :]), dim=1, keepdim=True)

    weight_x = torch.exp(-torch.mean(grad_i_x, dim=1, keepdim=True) * 10.0)
    weight_y = torch.exp(-torch.mean(grad_i_y, dim=1, keepdim=True) * 10.0)

    loss_x = grad_a_x * weight_x
    loss_y = grad_a_y * weight_y
    return loss_x.mean() + loss_y.mean()


class DehazingCompoundLoss(nn.Module):
    """Compound loss function for physics-guided dehazing network training."""

    def __init__(
        self,
        lambda_airlight: float = 1.0,
        lambda_recon: float = 1.5,
        lambda_ssim: float = 0.5,
        lambda_perceptual: float = 0.2,
        lambda_smoothness: float = 0.1,
        lambda_residual: float = 0.05,
        device: str = "cpu",
    ):
        super().__init__()
        self.w_airlight = lambda_airlight
        self.w_recon = lambda_recon
        self.w_ssim = lambda_ssim
        self.w_perceptual = lambda_perceptual
        self.w_smooth = lambda_smoothness
        self.w_residual = lambda_residual

        self.perceptual_module = VGGPerceptualLoss(device=device) if lambda_perceptual else None

    def forward(
        self,
        out_dict: dict,
        hazy_rgb: torch.Tensor,
        clean_rgb: torch.Tensor,
        trans_gt: torch.Tensor,
        airlight_gt: torch.Tensor,
        t_min: float = 0.05,
    ) -> tuple[torch.Tensor, dict]:
        """Compute compound loss.

        Args:
            out_dict: output of DS_GLAN containing A_pred, delta_z, etc.
            hazy_rgb: [B, 3, H, W]
            clean_rgb: [B, 3, H, W]
            trans_gt: [B, 1, H, W]
            airlight_gt: [B, 3, H, W]
        """
        A_pred = out_dict["A_pred"]
        delta_z = out_dict["delta_z"]

        # 1. Direct Airlight supervision loss
        loss_airlight = F.l1_loss(A_pred, airlight_gt)

        # 2. Physics-based reconstruction
        T_clamped = torch.clamp(trans_gt, min=t_min, max=1.0)
        I_pred = (hazy_rgb - A_pred * (1.0 - T_clamped)) / T_clamped
        I_pred_clipped = torch.clamp(I_pred, 0.0, 1.0)

        # Low-transmission weighting to prevent gradient explosion at near-zero T
        weight_T = torch.clamp(trans_gt, min=0.1, max=1.0)
        loss_recon = (torch.abs(I_pred_clipped - clean_rgb) * weight_T).mean()

        # 3. SSIM loss
        loss_ssim = ssim_loss_fn(I_pred_clipped, clean_rgb)

        # 4. Perceptual loss
        loss_perceptual = (self.perceptual_module(I_pred_clipped, clean_rgb)
                           if self.perceptual_module is not None else 0.0)

        # 5. Edge-aware smoothness
        loss_smooth = edge_aware_smoothness_loss(A_pred, hazy_rgb)

        # 6. Local residual regularizer
        loss_residual = torch.mean(delta_z**2)

        total_loss = (
            self.w_airlight * loss_airlight
            + self.w_recon * loss_recon
            + self.w_ssim * loss_ssim
            + self.w_perceptual * loss_perceptual
            + self.w_smooth * loss_smooth
            + self.w_residual * loss_residual
        )

        loss_breakdown = {
            "total": total_loss.item(),
            "airlight": loss_airlight.item(),
            "recon": loss_recon.item(),
            "ssim": loss_ssim.item(),
            "perceptual": loss_perceptual.item() if isinstance(loss_perceptual, torch.Tensor) else loss_perceptual,
            "smoothness": loss_smooth.item(),
            "residual": loss_residual.item(),
        }

        return total_loss, loss_breakdown
