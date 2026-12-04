"""Baseline AirlightNet: MobileNetV3-Small U-Net Atmospheric-Light Estimator.
Retained from previous research for rigorous comparative benchmark.
"""

from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _conv_bn_relu(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class _Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.block = nn.Sequential(_conv_bn_relu(cin + cskip, cout), _conv_bn_relu(cout, cout))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


def adapt_first_conv(conv: nn.Conv2d, in_channels: int = 4) -> nn.Conv2d:
    """Return a conv with ``in_channels`` inputs: pretrained RGB weights kept, extra = mean of RGB."""
    new = nn.Conv2d(
        in_channels,
        conv.out_channels,
        conv.kernel_size,
        conv.stride,
        conv.padding,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        new.weight[:, :3] = conv.weight
        if in_channels > 3:
            new.weight[:, 3:] = conv.weight.mean(dim=1, keepdim=True)
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


class AirlightNet(nn.Module):
    """Previous proposed architecture: U-Net with MobileNetV3-Small encoder."""

    TAPS = (0, 1, 3, 8, 12)  # feature indices of mobilenet_v3_small.features
    CH = (16, 16, 24, 48, 576)  # channels at strides 2, 4, 8, 16, 32

    def __init__(self, pretrained: bool = True, decoder_channels=(128, 64, 32, 24), out_channels: int = 3):
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        self.pretrained_loaded = False
        feats = None
        if pretrained:
            try:
                feats = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).features
                self.pretrained_loaded = True
            except Exception as e:
                import warnings

                warnings.warn(f"ImageNet weights unavailable ({type(e).__name__}); using random init.")
        if feats is None:
            feats = mobilenet_v3_small(weights=None).features
        feats[0][0] = adapt_first_conv(feats[0][0], 4)
        self.encoder = feats[: self.TAPS[-1] + 1]

        c2, c4, c8, c16, c32 = self.CH
        d1, d2, d3, d4 = decoder_channels
        self.up16 = _Up(c32, c16, d1)
        self.up8 = _Up(d1, c8, d2)
        self.up4 = _Up(d2, c4, d3)
        self.up2 = _Up(d3, c2, d4)
        self.stem1 = _conv_bn_relu(4, 16)  # full-resolution detail path
        self.up1 = _Up(d4, 16, 16)
        self.head = nn.Conv2d(16, out_channels, 1)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.is_trained = False

    def _normalise(self, x: torch.Tensor) -> torch.Tensor:
        rgb = (x[:, :3] - self.mean) / self.std
        t = (x[:, 3:4] - 0.5) / 0.5
        return torch.cat([rgb, t], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 4:
            raise ValueError(f"expected B x 4 x H x W (hazy RGB + T), got {tuple(x.shape)}")
        H, W = x.shape[-2:]
        ph, pw = (-H) % 32, (-W) % 32
        x = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        z = self._normalise(x)
        skips = []
        h = z
        for i, layer in enumerate(self.encoder):
            h = layer(h)
            if i in self.TAPS:
                skips.append(h)
        s2, s4, s8, s16, s32 = skips
        y = self.up16(s32, s16)
        y = self.up8(y, s8)
        y = self.up4(y, s4)
        y = self.up2(y, s2)
        y = self.up1(y, self.stem1(z))
        A = torch.sigmoid(self.head(y))
        return A[..., :H, :W]

    def save_checkpoint(self, path: str | Path, **extra) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.state_dict(), "trained": True, **extra}, path)

    def load_checkpoint(self, path: str | Path, map_location="cpu") -> dict:
        ck = torch.load(path, map_location=map_location)
        self.load_state_dict(ck["state_dict"])
        self.is_trained = bool(ck.get("trained", True))
        return ck
