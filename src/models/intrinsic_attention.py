import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_gaussian_kernel_2d(kernel_size: int = 5, sigma: float = 1.0) -> torch.Tensor:
    coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, kernel_size, kernel_size)


class IntrinsicAttention(nn.Module):
    """Single-channel Intrinsic Attention module (Section III.B, Fig. 3, Eqs. 7-10)."""

    def __init__(self, in_channels: int = 256, mid_channels: int = 128, gaussian_size: int = 5, gaussian_sigma: float = 1.0):
        super().__init__()
        self.in_channels = in_channels
        self.mid_channels = mid_channels
        self.gaussian_pad = gaussian_size // 2

        self.register_buffer("gaussian_kernel", _make_gaussian_kernel_2d(gaussian_size, gaussian_sigma))

        self.phi = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.psi = nn.Conv1d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.delta = nn.Conv1d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.rho = nn.Sequential(
            nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )
        self.refine_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )
        self.refine_head = nn.Conv2d(in_channels, 1, kernel_size=1)

    def build_region_maps(self, coarse_logits_lowres: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Construct foreground, background, and Gaussian-smoothed boundary maps (Eq. 7)."""
        m = torch.sigmoid(coarse_logits_lowres.float())
        m_f = torch.clamp(m - 0.5, min=0.0)
        m_b = torch.clamp(0.5 - m, min=0.0)

        b = (m >= 0.5).float()
        dilation = F.max_pool2d(b, kernel_size=3, stride=1, padding=1)
        erosion = -F.max_pool2d(-b, kernel_size=3, stride=1, padding=1)
        boundary = torch.clamp(dilation - erosion, min=0.0, max=1.0)
        m_bd = F.conv2d(boundary, self.gaussian_kernel.float(), padding=self.gaussian_pad)
        m_bd = torch.clamp(m_bd, min=0.0, max=1.0)
        return m_f, m_b, m_bd

    def forward(
        self,
        f: torch.Tensor,
        coarse_logits_lowres: torch.Tensor,
        return_internals: bool = False,
    ) -> tuple[torch.Tensor, dict | None]:
        """Refine single-channel coarse logits using pixel-to-region correlation learning."""
        if coarse_logits_lowres.shape[1] != 1:
            raise ValueError(f"IntrinsicAttention expects 1-channel logits, got {coarse_logits_lowres.shape[1]}")
        if f.shape[2:] != coarse_logits_lowres.shape[2:]:
            raise ValueError(f"Spatial mismatch between f {f.shape[2:]} and coarse logits {coarse_logits_lowres.shape[2:]}")

        bsz, ch, h, w = f.shape
        m_f, m_b, m_bd = self.build_region_maps(coarse_logits_lowres)

        # Eq. 8: Region embedding E in R^(B, 3, C) with spatial-sum normalization in float32
        m_stack = torch.cat([m_f, m_b, m_bd], dim=1)  # (B, 3, H, W)
        m_flat = m_stack.flatten(2)  # (B, 3, H*W)
        m_norm = m_flat / (m_flat.sum(dim=-1, keepdim=True) + 1e-6)
        f_flat = f.float().flatten(2).transpose(1, 2)  # (B, H*W, C)
        e = torch.bmm(m_norm, f_flat)  # (B, 3, C)

        # Eqs. 9-10: Pixel correlation attention and region feature aggregation
        phi_f = self.phi(f).flatten(2).transpose(1, 2)  # (B, H*W, C_mid)
        e_t = e.to(dtype=f.dtype).transpose(1, 2)  # (B, C, 3)
        psi_e = self.psi(e_t)  # (B, C_mid, 3)
        attn_logits = torch.bmm(phi_f, psi_e) / math.sqrt(self.mid_channels)  # (B, H*W, 3)
        s = F.softmax(attn_logits, dim=-1)  # (B, H*W, 3)

        delta_e = self.delta(e_t).transpose(1, 2)  # (B, 3, C_mid)
        s_delta = torch.bmm(s, delta_e)  # (B, H*W, C_mid)
        t = self.rho(s_delta.transpose(1, 2).view(bsz, self.mid_channels, h, w))  # (B, C, H, W)

        aug_feat = self.refine_conv(torch.cat([f, t], dim=1))
        final_logits_lowres = coarse_logits_lowres + self.refine_head(aug_feat)

        if not return_internals:
            return final_logits_lowres, None

        internals = {
            "m_f": m_f,
            "m_b": m_b,
            "m_bd": m_bd,
            "E": e,
            "s": s,
            "t": t,
        }
        return final_logits_lowres, internals
