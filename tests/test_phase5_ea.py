import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets import FundusLODODataset, ProstateLODODataset
from src.models import DeepLabV3Plus, DomainKnowledgeBank, ExtrinsicAttention


def make_balanced_subset(dataset, per_domain: int = 1) -> Subset:
    by_dom = {}
    for idx, item in enumerate(dataset.samples):
        by_dom.setdefault(item["domain"], []).append(idx)
    chosen = []
    for d in sorted(by_dom.keys()):
        chosen.extend(by_dom[d][:per_domain])
    return Subset(dataset, chosen)


class TestPhase5EA(unittest.TestCase):
    def test_shapes_and_softmax_normalization(self):
        # Fundus: K=3, 256x256 -> c4 is (B, 2048, 16, 16)
        ea_f = ExtrinsicAttention(num_domains=3)
        blocks_f = [
            torch.randn(4, 256, 64, 64),
            torch.randn(4, 512, 32, 32),
            torch.randn(4, 1024, 16, 16),
            torch.randn(4, 2048, 16, 16),
        ]
        bank_f = torch.randn(3, 2304)
        f_hat_f, v_f = ea_f(blocks_f, bank_f)
        self.assertEqual(tuple(f_hat_f.shape), (4, 2048, 16, 16))
        self.assertEqual(tuple(v_f.shape), (4, 3))
        self.assertTrue(torch.allclose(v_f.sum(dim=1), torch.ones(4), atol=1e-6))

        # Prostate: K=5, 384x384 -> c4 is (B, 2048, 24, 24)
        ea_p = ExtrinsicAttention(num_domains=5)
        blocks_p = [
            torch.randn(2, 256, 96, 96),
            torch.randn(2, 512, 48, 48),
            torch.randn(2, 1024, 24, 24),
            torch.randn(2, 2048, 24, 24),
        ]
        bank_p = torch.randn(5, 2304)
        f_hat_p, v_p = ea_p(blocks_p, bank_p)
        self.assertEqual(tuple(f_hat_p.shape), (2, 2048, 24, 24))
        self.assertEqual(tuple(v_p.shape), (2, 5))
        self.assertTrue(torch.allclose(v_p.sum(dim=1), torch.ones(2), atol=1e-6))

    def test_classification_loss_exact(self):
        for k in (3, 5):
            ea = ExtrinsicAttention(num_domains=k)
            labels = torch.arange(k, dtype=torch.long)

            perfect_v = F.one_hot(labels, num_classes=k).float()
            self.assertAlmostEqual(float(ea.compute_classification_loss(perfect_v, labels).item()), 0.0, places=6)

            uniform_v = torch.full((k, k), 1.0 / k)
            expected_mse = (k - 1) / (k * k)
            self.assertAlmostEqual(
                float(ea.compute_classification_loss(uniform_v, labels).item()), expected_mse, places=6
            )

    def test_strict_gradient_truncation_on_l_cla(self):
        model = DeepLabV3Plus(in_channels=3, out_channels=2, pretrained=False)
        ea = ExtrinsicAttention(num_domains=3)
        bank = torch.randn(3, 2304, requires_grad=True)

        x = torch.randn(3, 3, 128, 128)
        blocks = model.encode(x)
        for blk in blocks:
            blk.retain_grad()

        _, v = ea(blocks, bank)
        l_cla = ea.compute_classification_loss(v, torch.tensor([0, 1, 2], dtype=torch.long))

        model.zero_grad()
        ea.zero_grad()
        l_cla.backward()

        fc_grad = sum(p.grad.abs().sum().item() for p in ea.fc.parameters() if p.grad is not None)
        self.assertGreater(fc_grad, 0.0)

        # Encoder features and weights must receive zero / None gradients from L_cla
        for blk in blocks:
            self.assertTrue(blk.grad is None or float(blk.grad.abs().sum().item()) == 0.0)
        for p in list(model.stem.parameters()) + list(model.layer1.parameters()) + list(model.layer4.parameters()):
            self.assertTrue(p.grad is None or float(p.grad.abs().sum().item()) == 0.0)
        self.assertTrue(bank.grad is None or float(bank.grad.abs().sum().item()) == 0.0)

    def test_segmentation_gradient_flow_through_modulation(self):
        ea = ExtrinsicAttention(num_domains=3)
        blocks = [
            torch.randn(2, 256, 32, 32, requires_grad=True),
            torch.randn(2, 512, 16, 16, requires_grad=True),
            torch.randn(2, 1024, 8, 8, requires_grad=True),
            torch.randn(2, 2048, 8, 8, requires_grad=True),
        ]
        bank = torch.randn(3, 2304, requires_grad=True)

        f_hat, _ = ea(blocks, bank)
        loss = (f_hat ** 2).mean()
        loss.backward()

        self.assertIsNotNone(blocks[-1].grad)
        self.assertGreater(float(blocks[-1].grad.abs().sum().item()), 0.0)
        self.assertTrue(torch.all(torch.isfinite(blocks[-1].grad)))

        proj_grad = sum(p.grad.abs().sum().item() for p in ea.proj.parameters() if p.grad is not None)
        self.assertGreater(proj_grad, 0.0)

        self.assertIsNotNone(bank.grad)
        self.assertGreater(float(bank.grad.abs().sum().item()), 0.0)
        self.assertTrue(torch.all(torch.isfinite(bank.grad)))

    def test_gpu_integration_smoke_fundus_and_prostate(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        device = torch.device("cuda")

        configs = [
            ("Fundus F1", FundusLODODataset("F1", "train", augment=False), 3, 2, (256, 256)),
            ("Prostate BIDMC", ProstateLODODataset("BIDMC", "train", augment=False), 5, 1, (384, 384)),
        ]

        summaries = []
        for name, ds, k, out_ch, hw in configs:
            sub = make_balanced_subset(ds, per_domain=1)
            loader = DataLoader(sub, batch_size=k, shuffle=False)
            model = DeepLabV3Plus(in_channels=3, out_channels=out_ch, pretrained=True).to(device)
            dkb = DomainKnowledgeBank(num_domains=k, momentum=0.9).to(device)
            ea = ExtrinsicAttention(num_domains=k).to(device)

            dkb.initialize_from_loader(model, loader, device)
            model.train()
            dkb.train()
            ea.train()

            batch = next(iter(loader))
            imgs = batch[0].to(device)
            masks = batch[1].to(device)
            doms = batch[2].to(device)

            c1, c2, c3, c4 = model.encode(imgs)
            diff_bank = dkb(c1, c4, doms, update=True)
            f_hat, v = ea([c1, c2, c3, c4], diff_bank)

            aspp_feat = model.aspp(f_hat)
            low_proj = model.low_level_proj(c1)
            up_aspp = F.interpolate(aspp_feat, size=c1.shape[2:], mode="bilinear", align_corners=False)
            dec_feat = model.decoder(torch.cat([up_aspp, low_proj], dim=1))
            logits = F.interpolate(model.classifier(dec_feat), size=hw, mode="bilinear", align_corners=False)

            self.assertEqual(tuple(f_hat.shape), (k, 2048, hw[0] // 16, hw[1] // 16))
            self.assertEqual(tuple(logits.shape), (k, out_ch, hw[0], hw[1]))

            l_seg = F.binary_cross_entropy_with_logits(logits, masks)
            l_cla = ea.compute_classification_loss(v, doms)
            l_div = dkb.compute_divergence_loss(diff_bank)
            total_loss = l_seg + 0.1 * l_cla + 0.1 * l_div

            model.zero_grad()
            ea.zero_grad()
            total_loss.backward()

            for p in list(model.parameters()) + list(ea.parameters()):
                if p.grad is not None:
                    self.assertTrue(torch.all(torch.isfinite(p.grad)))

            summaries.append(
                f"{name}: F_hat={tuple(f_hat.shape)} logits={tuple(logits.shape)} "
                f"L_seg={l_seg.item():.4f} L_cla={l_cla.item():.4f} L_div={l_div.item():.4f}"
            )

        print("\n[Phase 5 GPU Integration] " + " | ".join(summaries), flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
