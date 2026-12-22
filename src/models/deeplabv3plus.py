import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50


class ConvBNReLU(nn.Module):
    """2D convolution followed by BatchNorm2d and in-place ReLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, padding: int = 0, dilation: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling module for output stride 16."""

    def __init__(self, in_ch: int = 2048, out_ch: int = 256, rates: tuple[int, ...] = (6, 12, 18), dropout: float = 0.1):
        super().__init__()
        self.branches = nn.ModuleList([ConvBNReLU(in_ch, out_ch, kernel_size=1)])
        for r in rates:
            self.branches.append(ConvBNReLU(in_ch, out_ch, kernel_size=3, padding=r, dilation=r))
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvBNReLU(in_ch, out_ch, kernel_size=1),
        )
        proj_in = out_ch * (len(rates) + 2)
        self.project = nn.Sequential(
            ConvBNReLU(proj_in, out_ch, kernel_size=1),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        feats = [branch(x) for branch in self.branches]
        pooled = F.interpolate(self.image_pool(x), size=(h, w), mode="bilinear", align_corners=False)
        feats.append(pooled)
        return self.project(torch.cat(feats, dim=1))


class DeepLabV3Plus(nn.Module):
    """DeepLabv3+ with ResNet-50 encoder (OS=16) and feature exposure for Phases 4-6."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        pretrained: bool = True,
        aspp_rates: tuple[int, ...] = (6, 12, 18),
        decoder_channels: int = 256,
        low_level_proj_channels: int = 48,
        dropout: float = 0.1,
    ):
        super().__init__()
        if in_channels != 3:
            raise ValueError(f"Expected in_channels=3 for ResNet-50 encoder, got {in_channels}")

        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet50(weights=weights, replace_stride_with_dilation=[False, False, True])

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1  # 256 ch, H/4
        self.layer2 = backbone.layer2  # 512 ch, H/8
        self.layer3 = backbone.layer3  # 1024 ch, H/16
        self.layer4 = backbone.layer4  # 2048 ch, H/16

        self.aspp = ASPP(2048, decoder_channels, rates=aspp_rates, dropout=dropout)
        self.low_level_proj = ConvBNReLU(256, low_level_proj_channels, kernel_size=1)
        self.decoder = nn.Sequential(
            ConvBNReLU(decoder_channels + low_level_proj_channels, decoder_channels, kernel_size=3, padding=1),
            ConvBNReLU(decoder_channels, decoder_channels, kernel_size=3, padding=1),
        )
        self.classifier = nn.Conv2d(decoder_channels, out_channels, kernel_size=1)

    def encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        s = self.stem(x)
        c1 = self.layer1(s)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        return [c1, c2, c3, c4]

    def forward(self, x: torch.Tensor, return_features: bool = False):
        in_h, in_w = x.shape[2:]
        c1, c2, c3, c4 = self.encode(x)

        aspp_feat = self.aspp(c4)
        low_proj = self.low_level_proj(c1)
        up_aspp = F.interpolate(aspp_feat, size=c1.shape[2:], mode="bilinear", align_corners=False)
        dec_feat = self.decoder(torch.cat([up_aspp, low_proj], dim=1))

        logits_low = self.classifier(dec_feat)
        logits = F.interpolate(logits_low, size=(in_h, in_w), mode="bilinear", align_corners=False)

        if not return_features:
            return logits

        features = {
            "low_level_feat": c1,
            "encoder_blocks": [c1, c2, c3, c4],
            "last_enc_feat": c4,
            "aspp_feat": aspp_feat,
            "dec_feat": dec_feat,
        }
        return logits, features
