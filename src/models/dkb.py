import torch
import torch.nn as nn
import torch.nn.functional as F


class DomainKnowledgeBank(nn.Module):
    """Domain Knowledge Bank (Section III.A.1, Eqs. 1-3).

    Stores running-average domain feature vectors of shape (K, N) where
    N = low_channels + high_channels (default 256 + 2048 = 2304).
    """

    def __init__(
        self,
        num_domains: int,
        low_channels: int = 256,
        high_channels: int = 2048,
        momentum: float = 0.9,
    ):
        super().__init__()
        if num_domains < 2:
            raise ValueError(f"num_domains must be >= 2 for divergence loss, got {num_domains}")
        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")

        self.num_domains = num_domains
        self.low_channels = low_channels
        self.high_channels = high_channels
        self.feature_dim = low_channels + high_channels
        self.momentum = float(momentum)

        self.register_buffer("bank", torch.zeros(num_domains, self.feature_dim, dtype=torch.float32))
        self.register_buffer("is_initialized", torch.tensor(False, dtype=torch.bool))

    def extract_sample_features(self, low_level_feat: torch.Tensor, last_enc_feat: torch.Tensor) -> torch.Tensor:
        """Upsample last encoder feature to low-level size, concat, and spatially average (Eq. 1)."""
        if low_level_feat.shape[1] != self.low_channels or last_enc_feat.shape[1] != self.high_channels:
            raise ValueError(
                f"Expected channels ({self.low_channels}, {self.high_channels}), "
                f"got ({low_level_feat.shape[1]}, {last_enc_feat.shape[1]})"
            )
        up_high = F.interpolate(
            last_enc_feat.float(),
            size=low_level_feat.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        cat_feat = torch.cat([low_level_feat.float(), up_high], dim=1)
        return cat_feat.mean(dim=(2, 3))

    @torch.no_grad()
    def initialize_from_loader(self, encoder_model: nn.Module, dataloader, device: torch.device) -> torch.Tensor:
        """Initialize bank[d] for all source domains d in {0..K-1} by dataset averaging."""
        was_training = encoder_model.training
        encoder_model.eval()

        sums = torch.zeros(self.num_domains, self.feature_dim, dtype=torch.float64, device=device)
        counts = torch.zeros(self.num_domains, dtype=torch.long, device=device)

        try:
            for batch in dataloader:
                images = batch[0].to(device, non_blocking=True)
                domain_labels = batch[2].to(device, non_blocking=True)

                if torch.any((domain_labels < 0) | (domain_labels >= self.num_domains)):
                    raise ValueError(f"Found invalid source domain label outside 0..{self.num_domains - 1}")

                _, feats = encoder_model(images, return_features=True)
                vecs = self.extract_sample_features(feats["low_level_feat"], feats["last_enc_feat"])

                for d in range(self.num_domains):
                    mask = domain_labels == d
                    if mask.any():
                        sums[d] += vecs[mask].sum(dim=0, dtype=torch.float64)
                        counts[d] += int(mask.sum().item())
        finally:
            encoder_model.train(was_training)

        missing = [d for d in range(self.num_domains) if int(counts[d].item()) == 0]
        if missing:
            raise AssertionError(f"Source domains missing during DKB initialization: {missing}")

        init_bank = (sums / counts.unsqueeze(1).to(torch.float64)).to(
            dtype=self.bank.dtype, device=self.bank.device
        )
        self.bank.copy_(init_bank)
        self.is_initialized.fill_(True)
        return self.bank.clone()

    def forward(
        self,
        low_level_feat: torch.Tensor,
        last_enc_feat: torch.Tensor,
        domain_labels: torch.Tensor | None = None,
        update: bool = True,
    ) -> torch.Tensor:
        """Return differentiable bank tensor during training updates, or frozen bank otherwise (Eq. 2)."""
        if not bool(self.is_initialized.item()):
            raise RuntimeError("DomainKnowledgeBank must be initialized before calling forward().")

        if not (self.training and update):
            return self.bank

        if domain_labels is None:
            raise ValueError("domain_labels must be provided when updating DKB during training.")

        sample_vecs = self.extract_sample_features(low_level_feat, last_enc_feat)
        updated_rows = []
        for d in range(self.num_domains):
            mask = domain_labels == d
            prev = self.bank[d].detach().clone()
            if mask.any():
                b_d_batch = sample_vecs[mask].mean(dim=0)
                b_d_new = self.momentum * prev + (1.0 - self.momentum) * b_d_batch
            else:
                b_d_new = prev
            updated_rows.append(b_d_new)

        diff_bank = torch.stack(updated_rows, dim=0)
        with torch.no_grad():
            self.bank.copy_(diff_bank.detach())
        return diff_bank

    def compute_divergence_loss(self, bank_tensor: torch.Tensor | None = None) -> torch.Tensor:
        """Compute pairwise cosine-similarity divergence L_div across p != q (Eq. 3)."""
        b = self.bank if bank_tensor is None else bank_tensor
        k = b.shape[0]
        sims = []
        for p in range(k):
            for q in range(k):
                if p != q:
                    sims.append(F.cosine_similarity(b[p], b[q], dim=0))
        return torch.stack(sims).sum() / float(k * (k - 1))
