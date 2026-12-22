import torch
import torch.nn as nn
import torch.nn.functional as F

from .deeplabv3plus import DeepLabV3Plus
from .dkb import DomainKnowledgeBank
from .extrinsic_attention import ExtrinsicAttention
from .intrinsic_attention import IntrinsicAttention


class DomainAwareDualAttentionNet(nn.Module):
    """Full Domain-Aware Dual Attention Network integrating DeepLabv3+, DKB, EA, and IA."""

    def __init__(
        self,
        num_domains: int,
        out_channels: int = 1,
        pretrained: bool = True,
        dkb_momentum: float = 0.9,
        use_dkb: bool = True,
        use_ea: bool = True,
        use_ia: bool = True,
    ):
        super().__init__()
        if out_channels not in (1, 2):
            raise ValueError(f"Expected out_channels in {{1, 2}}, got {out_channels}")

        self.num_domains = num_domains
        self.out_channels = out_channels
        self.use_dkb = use_dkb
        self.use_ea = use_ea
        self.use_ia = use_ia

        self.backbone = DeepLabV3Plus(in_channels=3, out_channels=out_channels, pretrained=pretrained)
        self.dkb = DomainKnowledgeBank(num_domains=num_domains, momentum=dkb_momentum)
        self.ea = ExtrinsicAttention(num_domains=num_domains)

        if out_channels == 1:
            self.ia = IntrinsicAttention(in_channels=256, mid_channels=128)
        else:
            self.ia_oc = IntrinsicAttention(in_channels=256, mid_channels=128)
            self.ia_od = IntrinsicAttention(in_channels=256, mid_channels=128)

    @torch.no_grad()
    def initialize_dkb(self, dataloader, device: torch.device) -> torch.Tensor:
        """Initialize the Domain Knowledge Bank from a source-domain training DataLoader."""
        return self.dkb.initialize_from_loader(self.backbone, dataloader, device)

    def forward(
        self,
        x: torch.Tensor,
        domain_labels: torch.Tensor | None = None,
        mode: str = "full",
        update_dkb: bool = True,
    ) -> dict:
        if mode == "pretrain":
            coarse_logits, feats = self.backbone(x, return_features=True)
            return {
                "coarse_logits": coarse_logits,
                "final_logits": coarse_logits,
                "features": feats,
            }

        if mode != "full":
            raise ValueError(f"Unsupported mode: {mode}. Expected 'pretrain' or 'full'.")

        in_h, in_w = x.shape[2:]
        c1, c2, c3, c4 = self.backbone.encode(x)

        if self.use_dkb:
            diff_bank = self.dkb(c1, c4, domain_labels=domain_labels, update=(self.training and update_dkb))
            l_div = self.dkb.compute_divergence_loss(diff_bank)
        else:
            diff_bank = self.dkb.bank.detach()
            l_div = x.new_zeros((), dtype=torch.float32)

        if self.use_ea:
            c4_mod, v = self.ea([c1, c2, c3, c4], diff_bank)
            l_cla = (
                self.ea.compute_classification_loss(v, domain_labels)
                if domain_labels is not None
                else x.new_zeros((), dtype=torch.float32)
            )
        else:
            c4_mod = c4
            v = None
            l_cla = x.new_zeros((), dtype=torch.float32)

        aspp_feat = self.backbone.aspp(c4_mod)
        low_proj = self.backbone.low_level_proj(c1)
        up_aspp = F.interpolate(aspp_feat, size=c1.shape[2:], mode="bilinear", align_corners=False)
        dec_feat = self.backbone.decoder(torch.cat([up_aspp, low_proj], dim=1))

        coarse_logits_low = self.backbone.classifier(dec_feat)
        coarse_logits = F.interpolate(coarse_logits_low, size=(in_h, in_w), mode="bilinear", align_corners=False)

        if self.use_ia:
            if self.out_channels == 1:
                final_logits_low, _ = self.ia(dec_feat, coarse_logits_low)
            else:
                oc_low, _ = self.ia_oc(dec_feat, coarse_logits_low[:, 0:1])
                od_low, _ = self.ia_od(dec_feat, coarse_logits_low[:, 1:2])
                final_logits_low = torch.cat([oc_low, od_low], dim=1)
            final_logits = F.interpolate(final_logits_low, size=(in_h, in_w), mode="bilinear", align_corners=False)
        else:
            final_logits = coarse_logits

        return {
            "coarse_logits": coarse_logits,
            "final_logits": final_logits,
            "v": v,
            "l_div": l_div,
            "l_cla": l_cla,
        }

    def compute_loss(
        self,
        outputs: dict,
        targets: torch.Tensor,
        alpha1: float = 0.1,
        alpha2: float = 0.1,
    ) -> tuple[torch.Tensor, dict]:
        """Compute L_all = BCE(coarse, y) + BCE(final, y) + alpha1 * L_cla + alpha2 * L_div (Eqs. 11-12)."""
        l_coarse = F.binary_cross_entropy_with_logits(outputs["coarse_logits"], targets)
        l_final = F.binary_cross_entropy_with_logits(outputs["final_logits"], targets)
        l_seg = l_coarse + l_final
        l_cla = outputs["l_cla"]
        l_div = outputs["l_div"]
        l_all = l_seg + alpha1 * l_cla + alpha2 * l_div

        stats = {
            "l_all": float(l_all.detach().item()),
            "l_seg": float(l_seg.detach().item()),
            "l_coarse": float(l_coarse.detach().item()),
            "l_final": float(l_final.detach().item()),
            "l_cla": float(l_cla.detach().item()),
            "l_div": float(l_div.detach().item()),
        }
        return l_all, stats
