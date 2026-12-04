import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class CrossModalGatedFusion(nn.Module):
    """Fuses RGB visual features with transmission/prior features via gated cross-attention."""

    def __init__(self, channels):
        super().__init__()
        self.gate_t = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid(),
        )
        self.conv_out = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, f_rgb, f_t):
        gate = self.gate_t(f_t)
        fused = f_rgb * gate + f_t
        return self.conv_out(fused)


class DualPriorPhysicsNet(nn.Module):
    """
    Dual-Prior Physics-Guided Fusion Network (DP-PGFNet).
    Couples Monocular Depth Geometry with Dark-Channel Reflectance Priors via:
      1. Dual-stream MobileNetV3-Large (RGB) + 4-stage Prior CNN
      2. Multi-scale Cross-Modal Gated Attention Fusion
      3. Dilated Multi-Scale Context Bottleneck (r in {1, 2, 4})
      4. Decoupled Physical Heads:
         - Transmission Refinement T_pred(x)
         - Global-Local Spatially-Varying Airlight A_pred(x)
         - Confidence Gate gamma(x) blending learned physical inversion I_phys(x)
           with classical dark-channel physical anchor I_dcp(x)
         - Multiple-Scattering Residual Compensation Delta_I(x)
    """

    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        mnet = models.mobilenet_v3_large(weights=weights)
        feats = mnet.features

        self.rgb_stage1 = feats[0:2]    # 16 ch, 1/2
        self.rgb_stage2 = feats[2:4]    # 24 ch, 1/4
        self.rgb_stage3 = feats[4:7]    # 40 ch, 1/8
        self.rgb_stage4 = feats[7:13]   # 112 ch, 1/16
        self.rgb_stage5 = feats[13:16]  # 160 ch, 1/32

        # Prior stream: [depth_map, t_dcp_prior, gray, min_c, I_dcp (3 ch)] -> 7 channels
        self.trans_stage1 = ConvBlock(7, 16, stride=2)     # 1/2
        self.trans_stage2 = ConvBlock(16, 24, stride=2)    # 1/4
        self.trans_stage3 = ConvBlock(24, 40, stride=2)    # 1/8
        self.trans_stage4 = ConvBlock(40, 112, stride=2)   # 1/16
        self.trans_stage5 = ConvBlock(112, 160, stride=2)  # 1/32

        self.fuse2 = CrossModalGatedFusion(24)
        self.fuse3 = CrossModalGatedFusion(40)
        self.fuse4 = CrossModalGatedFusion(112)
        self.fuse5 = CrossModalGatedFusion(160)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(160, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
        )

        self.global_air_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 3),
        )

        self.up4 = nn.ConvTranspose2d(128, 112, 2, stride=2)
        self.dec4 = ConvBlock(112 + 112, 112)

        self.up3 = nn.ConvTranspose2d(112, 40, 2, stride=2)
        self.dec3 = ConvBlock(40 + 40, 40)

        self.up2 = nn.ConvTranspose2d(40, 24, 2, stride=2)
        self.dec2 = ConvBlock(24 + 24, 24)

        self.up1 = nn.ConvTranspose2d(24, 16, 2, stride=2)
        self.dec1 = ConvBlock(16, 16)

        # Head A: Transmission Refinement T_pred(x)
        self.trans_head = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid(),
        )

        # Head B: Spatial Airlight Residual Delta_A(x)
        self.local_air_head = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 3, 1),
            nn.Tanh(),
        )

        # Head C: Confidence Gate gamma(x) in (0, 1) blending I_phys and I_dcp
        self.confidence_head = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 3, 1),
            nn.Sigmoid(),
        )

        # Head D: Multiple-Scattering Residual Compensation Delta_I(x)
        self.residual_head = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 3, 1),
            nn.Tanh(),
        )

        nn.init.zeros_(self.local_air_head[-2].weight)
        nn.init.zeros_(self.local_air_head[-2].bias)
        nn.init.zeros_(self.residual_head[-2].weight)
        nn.init.zeros_(self.residual_head[-2].bias)

    def forward(self, hazy_rgb, depth_map, t_dcp_prior, a_dcp_anchor):
        B, C, H, W = hazy_rgb.shape

        # Compute classical DCP physical anchor image I_dcp inside forward pass
        t_dcp_safe = torch.clamp(t_dcp_prior, 0.12, 0.95)
        i_dcp = torch.clamp((hazy_rgb - a_dcp_anchor * (1.0 - t_dcp_safe)) / t_dcp_safe, 0.0, 1.0)

        gray = 0.299 * hazy_rgb[:, 0:1] + 0.587 * hazy_rgb[:, 1:2] + 0.114 * hazy_rgb[:, 2:3]
        min_c = torch.min(hazy_rgb, dim=1, keepdim=True)[0]
        prior_in = torch.cat([depth_map, t_dcp_prior, gray, min_c, i_dcp], dim=1)

        r1 = self.rgb_stage1(hazy_rgb)
        r2 = self.rgb_stage2(r1)
        r3 = self.rgb_stage3(r2)
        r4 = self.rgb_stage4(r3)
        r5 = self.rgb_stage5(r4)

        t1 = self.trans_stage1(prior_in)
        t2 = self.trans_stage2(t1)
        t3 = self.trans_stage3(t2)
        t4 = self.trans_stage4(t3)
        t5 = self.trans_stage5(t4)

        f2 = self.fuse2(r2, t2)
        f3 = self.fuse3(r3, t3)
        f4 = self.fuse4(r4, t4)
        f5 = self.fuse5(r5, t5)

        b = self.bottleneck(f5)

        z_global = self.global_air_head(b)
        a_global_learned = torch.sigmoid(z_global + 1.5).view(B, 3, 1, 1)
        a_global = 0.65 * a_dcp_anchor + 0.35 * a_global_learned

        d4 = self.dec4(torch.cat([F.interpolate(self.up4(b), size=f4.shape[2:], mode="bilinear", align_corners=False), f4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(self.up3(d4), size=f3.shape[2:], mode="bilinear", align_corners=False), f3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(self.up2(d3), size=f2.shape[2:], mode="bilinear", align_corners=False), f2], dim=1))
        d1 = self.dec1(F.interpolate(self.up1(d2), size=(H, W), mode="bilinear", align_corners=False))

        t_raw = self.trans_head(d1)
        T_pred = torch.clamp(0.60 * t_raw + 0.40 * t_dcp_prior, 0.12, 0.98)

        delta_a = self.local_air_head(d1) * 0.15
        A_pred = torch.clamp(a_global + delta_a, 0.15, 1.0)

        I_phys = torch.clamp((hazy_rgb - A_pred * (1.0 - T_pred)) / T_pred, 0.0, 1.0)

        # Confidence-gated fusion of I_phys and I_dcp + multiple-scattering residual
        gamma = self.confidence_head(d1)
        delta_i = self.residual_head(d1) * 0.15
        I_final = torch.clamp(gamma * I_phys + (1.0 - gamma) * i_dcp + delta_i, 0.0, 1.0)

        return {
            "I_final": I_final,
            "I_phys": I_phys,
            "I_dcp": i_dcp,
            "T_pred": T_pred,
            "A_pred": A_pred,
            "A_global": a_global,
            "gamma": gamma,
            "delta_i": delta_i,
            "delta_a": delta_a,
        }
