import torch
import torch.nn as nn
import torch.nn.functional as F


class ExtrinsicAttention(nn.Module):
    """Extrinsic Attention module (Section III.A.2, Eqs. 4-6)."""

    def __init__(
        self,
        num_domains: int,
        enc_channels: tuple[int, ...] = (256, 512, 1024, 2048),
        bank_dim: int = 2304,
        target_channels: int = 2048,
    ):
        super().__init__()
        if num_domains < 2:
            raise ValueError(f"num_domains must be >= 2, got {num_domains}")

        self.num_domains = num_domains
        self.enc_channels = tuple(enc_channels)
        self.pooled_dim = sum(self.enc_channels)
        self.bank_dim = bank_dim
        self.target_channels = target_channels

        self.fc = nn.Linear(self.pooled_dim, num_domains)
        self.proj = nn.Linear(bank_dim, target_channels)

    def forward(
        self,
        encoder_blocks: list[torch.Tensor] | tuple[torch.Tensor, ...],
        bank: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute domain similarity vector V (with detached GAP features) and modulated F_hat."""
        if len(encoder_blocks) != len(self.enc_channels):
            raise ValueError(f"Expected {len(self.enc_channels)} encoder blocks, got {len(encoder_blocks)}")
        for blk, exp_ch in zip(encoder_blocks, self.enc_channels):
            if blk.shape[1] != exp_ch:
                raise ValueError(f"Expected block channel dim {exp_ch}, got {blk.shape[1]}")

        if bank.shape != (self.num_domains, self.bank_dim):
            raise ValueError(f"Expected bank shape {(self.num_domains, self.bank_dim)}, got {tuple(bank.shape)}")

        f = encoder_blocks[-1]
        if f.shape[1] != self.target_channels:
            raise ValueError(f"Expected last encoder channels {self.target_channels}, got {f.shape[1]}")

        # Eq. 4: Global average pool each block, concat, truncate gradient before FC, then softmax
        pooled = torch.cat([blk.mean(dim=(2, 3)) for blk in encoder_blocks], dim=1)
        pooled_detached = pooled.detach()
        v = F.softmax(self.fc(pooled_detached), dim=1)  # (B, K)

        # Eq. 6: Bank-weighted representation A -> 2048 projection -> residual modulation F_hat = F * A + F
        a = torch.matmul(v, bank.to(dtype=v.dtype, device=v.device))  # (B, 2304)
        a_proj = self.proj(a).view(f.shape[0], self.target_channels, 1, 1)  # (B, 2048, 1, 1)
        f_hat = f * a_proj + f
        return f_hat, v

    def compute_classification_loss(self, v: torch.Tensor, domain_labels: torch.Tensor) -> torch.Tensor:
        """Compute MSE domain classification loss L_cla against one-hot domain labels (Eq. 5)."""
        if torch.any((domain_labels < 0) | (domain_labels >= self.num_domains)):
            raise ValueError(f"domain_labels must be in 0..{self.num_domains - 1}")
        v_hat = F.one_hot(domain_labels, num_classes=self.num_domains).to(dtype=v.dtype, device=v.device)
        return ((v_hat - v) ** 2).mean()
