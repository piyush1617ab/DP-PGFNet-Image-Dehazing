"""DS-GLAN: Dual-Stream Global-Local Atmospheric-Light Network
Architecture for Physics-Guided Single Image Dehazing.
"""

from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def conv_bn_act(cin: int, cout: int, k: int = 3, s: int = 1, p: int = 1, d: int = 1) -> nn.Sequential:
    """Standard Conv2d + BatchNorm2d + SiLU block."""
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride=s, padding=p, dilation=d, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
    )


class DilatedBottleneckContext(nn.Module):
    """Multi-scale atrous context module at the network bottleneck."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid_ch = out_ch // 4
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
        )
        self.b2 = conv_bn_act(in_ch, mid_ch, k=3, p=2, d=2)
        self.b3 = conv_bn_act(in_ch, mid_ch, k=3, p=4, d=4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.b4 = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 1),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(mid_ch * 4, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        f1 = self.b1(x)
        f2 = self.b2(x)
        f3 = self.b3(x)
        f4 = F.interpolate(self.b4(self.pool(x)), size=(h, w), mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([f1, f2, f3, f4], dim=1))


class LightweightGatedFusion(nn.Module):
    """Haze-aware cross-modal gated feature fusion between RGB and Transmission."""

    def __init__(self, c_rgb: int, c_t: int, c_out: int):
        super().__init__()
        mid_ch = min(c_rgb, 128)
        self.proj_rgb = nn.Sequential(
            nn.Conv2d(c_rgb, mid_ch, 1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
        )
        self.proj_t = nn.Sequential(
            nn.Conv2d(c_t, mid_ch, 1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(mid_ch * 2, mid_ch, 1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, 3, padding=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.Conv2d(mid_ch, mid_ch, 1),
            nn.Sigmoid(),
        )
        self.out_conv = nn.Sequential(
            nn.Conv2d(mid_ch * 2, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, f_rgb: torch.Tensor, f_t: torch.Tensor) -> torch.Tensor:
        if f_t.shape[-2:] != f_rgb.shape[-2:]:
            f_t = F.interpolate(f_t, size=f_rgb.shape[-2:], mode="bilinear", align_corners=False)
        r = self.proj_rgb(f_rgb)
        t = self.proj_t(f_t)
        g = self.gate(torch.cat([r, t], dim=1))
        fused = r * g + t * (1.0 - g)
        return self.out_conv(torch.cat([fused, r], dim=1))


class TransmissionEncoder(nn.Module):
    """Dedicated lightweight CNN encoder for the transmission map."""

    def __init__(self, ch_list=(16, 24, 40, 64, 128)):
        super().__init__()
        c0, c1, c2, c3, c4 = ch_list
        self.s2 = nn.Sequential(conv_bn_act(1, c0, k=3, s=2, p=1), conv_bn_act(c0, c0, k=3, s=1, p=1))
        self.s4 = nn.Sequential(conv_bn_act(c0, c1, k=3, s=2, p=1), conv_bn_act(c1, c1, k=3, s=1, p=1))
        self.s8 = nn.Sequential(conv_bn_act(c1, c2, k=3, s=2, p=1), conv_bn_act(c2, c2, k=3, s=1, p=1))
        self.s16 = nn.Sequential(conv_bn_act(c2, c3, k=3, s=2, p=1), conv_bn_act(c3, c3, k=3, s=1, p=1))
        self.s32 = nn.Sequential(conv_bn_act(c3, c4, k=3, s=2, p=1), conv_bn_act(c4, c4, k=3, s=1, p=1))

    def forward(self, t: torch.Tensor):
        t2 = self.s2(t)
        t4 = self.s4(t2)
        t8 = self.s8(t4)
        t16 = self.s16(t8)
        t32 = self.s32(t16)
        return t2, t4, t8, t16, t32


class DecoderBlock(nn.Module):
    """Progressive upsampling and skip-connection fusion block."""

    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.conv = nn.Sequential(
            conv_bn_act(cin + cskip, cout, 3, p=1),
            conv_bn_act(cout, cout, 3, p=1),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class DS_GLAN(nn.Module):
    """Dual-Stream Global-Local Atmospheric-Light Network (DS-GLAN)."""

    RGB_TAPS = (1, 3, 6, 12, 16)
    RGB_CH = (16, 24, 40, 112, 960)
    T_CH = (16, 24, 40, 64, 128)
    FUSED_CH = (16, 24, 40, 80, 256)

    def __init__(self, pretrained: bool = True, decoder_channels=(128, 64, 32, 24)):
        super().__init__()
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        rgb_backbone = models.mobilenet_v3_large(weights=weights)
        self.rgb_encoder = rgb_backbone.features
        self.trans_encoder = TransmissionEncoder(self.T_CH)

        # Multi-scale haze-aware fusion
        self.fusions = nn.ModuleList([
            LightweightGatedFusion(crgb, ct, cfuse)
            for crgb, ct, cfuse in zip(self.RGB_CH, self.T_CH, self.FUSED_CH)
        ])

        # Bottleneck context
        self.bottleneck = DilatedBottleneckContext(self.FUSED_CH[-1], 256)

        # Global atmospheric-light head (predicts global logits z_global in R^3)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 3),
        )
        with torch.no_grad():
            self.global_head[-1].bias.fill_(1.8)

        # Multi-scale decoder
        d1, d2, d3, d4 = decoder_channels
        self.up16 = DecoderBlock(256, self.FUSED_CH[3], d1)
        self.up8 = DecoderBlock(d1, self.FUSED_CH[2], d2)
        self.up4 = DecoderBlock(d2, self.FUSED_CH[1], d3)
        self.up2 = DecoderBlock(d3, self.FUSED_CH[0], d4)
        self.stem_full = conv_bn_act(4, 16, 3, p=1)
        self.up1 = DecoderBlock(d4, 16, 16)

        # Local atmospheric-light residual head (predicts delta_z(x) in R^{3 x H x W})
        self.local_head = nn.Sequential(
            conv_bn_act(16, 16, 3, p=1),
            nn.Conv2d(16, 3, 3, padding=1),
        )
        # Initialize local residual head weights and biases strictly to zero
        nn.init.zeros_(self.local_head[-1].weight)
        nn.init.zeros_(self.local_head[-1].bias)

        # Learnable residual influence factor alpha
        self.alpha = nn.Parameter(torch.tensor(0.1))

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.is_trained = False

    def forward(self, hazy_rgb: torch.Tensor, transmission: torch.Tensor) -> dict:
        """Forward pass.

        Args:
            hazy_rgb: [B, 3, H, W] in [0, 1]
            transmission: [B, 1, H, W] in [0, 1]

        Returns:
            dict containing:
                'A_pred': [B, 3, H, W] final atmospheric-light map in (0, 1)
                'A_global': [B, 3] global RGB atmospheric-light estimate
                'delta_z': [B, 3, H, W] local spatial residual in logit space
                'z_global': [B, 3] global logits
                'alpha': scalar learnable coefficient
        """
        B, C, H, W = hazy_rgb.shape

        # Reflection pad to multiple of 32 for clean U-Net operations
        pad_h = (32 - H % 32) % 32
        pad_w = (32 - W % 32) % 32
        if pad_h > 0 or pad_w > 0:
            hazy_rgb = F.pad(hazy_rgb, (0, pad_w, 0, pad_h), mode="reflect")
            transmission = F.pad(transmission, (0, pad_w, 0, pad_h), mode="reflect")

        # Channel normalization
        norm_rgb = (hazy_rgb - self.mean) / self.std
        norm_t = (transmission - 0.5) / 0.5

        # 1. Multi-scale RGB feature extraction
        rgb_skips = []
        feat = norm_rgb
        for i, layer in enumerate(self.rgb_encoder):
            feat = layer(feat)
            if i in self.RGB_TAPS:
                rgb_skips.append(feat)

        # 2. Transmission features
        t_skips = self.trans_encoder(norm_t)

        # 3. Haze-aware feature fusion at strides 2, 4, 8, 16, 32
        fused = [fusion(fr, ft) for fusion, fr, ft in zip(self.fusions, rgb_skips, t_skips)]

        # 4. Multi-scale context bottleneck
        bneck = self.bottleneck(fused[4])

        # 5. Global atmospheric-light head
        g_feat = self.global_pool(bneck).flatten(1)
        z_global = self.global_head(g_feat)  # [B, 3]
        A_global = torch.sigmoid(z_global)   # [B, 3]

        # 6. Progressive U-Net decoder
        d16 = self.up16(bneck, fused[3])
        d8 = self.up8(d16, fused[2])
        d4 = self.up4(d8, fused[1])
        d2 = self.up2(d4, fused[0])
        stem = self.stem_full(torch.cat([norm_rgb, norm_t], dim=1))
        d1 = self.up1(d2, stem)

        # 7. Local residual head
        delta_z = self.local_head(d1)  # [B, 3, H_pad, W_pad]

        # 8. Combined logit formulation: z_pred(x) = z_global + alpha * delta_z(x)
        z_global_map = z_global.view(B, 3, 1, 1)
        z_pred = z_global_map + self.alpha * delta_z
        A_pred = torch.sigmoid(z_pred)

        # Crop back to original dimensions
        if pad_h > 0 or pad_w > 0:
            A_pred = A_pred[:, :, :H, :W]
            delta_z = delta_z[:, :, :H, :W]

        return {
            "A_pred": A_pred,
            "A_global": A_global,
            "delta_z": delta_z,
            "z_global": z_global,
            "alpha": self.alpha,
        }

    def save_checkpoint(self, path: str | Path, **extra) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.state_dict(), "trained": True, **extra}, path)

    def load_checkpoint(self, path: str | Path, map_location="cpu") -> dict:
        ck = torch.load(path, map_location=map_location)
        self.load_state_dict(ck["state_dict"])
        self.is_trained = bool(ck.get("trained", True))
        return ck
