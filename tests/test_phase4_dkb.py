import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets import FundusLODODataset, ProstateLODODataset
from src.models import DeepLabV3Plus, DomainKnowledgeBank


class MockEncoder(nn.Module):
    """Deterministic encoder mapping input[b, 0, 0, 0] to known c1 and c4 values."""

    def forward(self, x: torch.Tensor, return_features: bool = False):
        b = x.shape[0]
        scale = x[:, 0, 0, 0].view(b, 1, 1, 1)
        c1 = torch.ones(b, 256, 8, 8, device=x.device, dtype=x.dtype) * scale
        c4 = torch.ones(b, 2048, 2, 2, device=x.device, dtype=x.dtype) * (2.0 * scale)
        feats = {"low_level_feat": c1, "last_enc_feat": c4}
        return x, feats


def make_balanced_subset(dataset, per_domain: int = 2) -> Subset:
    by_dom = {}
    for idx, item in enumerate(dataset.samples):
        d = item["domain"]
        by_dom.setdefault(d, []).append(idx)
    chosen = []
    for d in sorted(by_dom.keys()):
        chosen.extend(by_dom[d][:per_domain])
    return Subset(dataset, chosen)


class TestPhase4DKB(unittest.TestCase):
    def test_shapes_fundus_and_prostate(self):
        dkb_f = DomainKnowledgeBank(num_domains=3)
        dkb_p = DomainKnowledgeBank(num_domains=5)
        self.assertEqual(tuple(dkb_f.bank.shape), (3, 2304))
        self.assertEqual(tuple(dkb_p.bank.shape), (5, 2304))
        self.assertFalse(bool(dkb_f.is_initialized.item()))

        with self.assertRaises(RuntimeError):
            dkb_f(torch.randn(2, 256, 64, 64), torch.randn(2, 2048, 16, 16), torch.tensor([0, 1]))

    def test_initialize_from_loader_exact(self):
        # 3 domains: domain 0 has scales [1, 3] (mean=2), domain 1 has [4, 6] (mean=5), domain 2 has [10]
        imgs = torch.zeros(5, 3, 16, 16)
        scales = [1.0, 3.0, 4.0, 6.0, 10.0]
        for i, s in enumerate(scales):
            imgs[i, 0, 0, 0] = s
        masks = torch.zeros(5, 1, 16, 16)
        doms = torch.tensor([0, 0, 1, 1, 2], dtype=torch.long)
        loader = DataLoader(TensorDataset(imgs, masks, doms), batch_size=2, shuffle=False)

        dkb = DomainKnowledgeBank(num_domains=3)
        enc = MockEncoder()
        dkb.initialize_from_loader(enc, loader, torch.device("cpu"))
        self.assertTrue(bool(dkb.is_initialized.item()))

        expected_means = [2.0, 5.0, 10.0]
        for d, m in enumerate(expected_means):
            self.assertTrue(torch.allclose(dkb.bank[d, :256], torch.full((256,), m)))
            self.assertTrue(torch.allclose(dkb.bank[d, 256:], torch.full((2048,), 2.0 * m)))

    def test_momentum_update_and_eval_freeze(self):
        dkb = DomainKnowledgeBank(num_domains=3, momentum=0.9)
        init_vals = torch.tensor([1.0, 2.0, 3.0]).unsqueeze(1).expand(3, 2304).clone()
        dkb.bank.copy_(init_vals)
        dkb.is_initialized.fill_(True)

        # Batch contains only domain 0 (val=11.0) and domain 2 (val=13.0); domain 1 absent
        c1 = torch.zeros(2, 256, 8, 8)
        c4 = torch.zeros(2, 2048, 2, 2)
        c1[0].fill_(11.0)
        c4[0].fill_(11.0)
        c1[1].fill_(13.0)
        c4[1].fill_(13.0)
        dom_labels = torch.tensor([0, 2], dtype=torch.long)

        dkb.train()
        diff_bank = dkb(c1, c4, dom_labels, update=True)
        # d=0: 0.9*1 + 0.1*11 = 2.0; d=1: unchanged 2.0; d=2: 0.9*3 + 0.1*13 = 4.0
        self.assertTrue(torch.allclose(diff_bank[0], torch.full((2304,), 2.0)))
        self.assertTrue(torch.allclose(diff_bank[1], torch.full((2304,), 2.0)))
        self.assertTrue(torch.allclose(diff_bank[2], torch.full((2304,), 4.0)))
        self.assertTrue(torch.allclose(dkb.bank, diff_bank.detach()))

        # Eval mode freeze check
        bank_before = dkb.bank.clone()
        dkb.eval()
        frozen_out = dkb(c1 * 100.0, c4 * 100.0, dom_labels, update=True)
        self.assertTrue(torch.equal(bank_before, dkb.bank))
        self.assertTrue(torch.equal(bank_before, frozen_out))

        # Train mode with update=False freeze check
        dkb.train()
        frozen_out2 = dkb(c1 * 100.0, c4 * 100.0, dom_labels, update=False)
        self.assertTrue(torch.equal(bank_before, dkb.bank))
        self.assertTrue(torch.equal(bank_before, frozen_out2))

    def test_divergence_loss_exact(self):
        dkb = DomainKnowledgeBank(num_domains=3)
        identical = torch.ones(3, 2304)
        self.assertAlmostEqual(float(dkb.compute_divergence_loss(identical).item()), 1.0, places=6)

        orthogonal = torch.zeros(3, 2304)
        orthogonal[0, 0] = 1.0
        orthogonal[1, 1] = 1.0
        orthogonal[2, 2] = 1.0
        self.assertAlmostEqual(float(dkb.compute_divergence_loss(orthogonal).item()), 0.0, places=6)

    def test_gradient_flow_to_encoder(self):
        model = DeepLabV3Plus(in_channels=3, out_channels=2, pretrained=False)
        dkb = DomainKnowledgeBank(num_domains=3, momentum=0.9)

        # Initialize bank cleanly
        x_init = torch.randn(3, 3, 128, 128)
        dom_init = torch.tensor([0, 1, 2], dtype=torch.long)
        init_loader = DataLoader(TensorDataset(x_init, torch.zeros(3, 2, 128, 128), dom_init), batch_size=3)
        dkb.initialize_from_loader(model, init_loader, torch.device("cpu"))

        model.train()
        dkb.train()
        x = torch.randn(3, 3, 128, 128)
        _, feats = model(x, return_features=True)
        diff_bank = dkb(feats["low_level_feat"], feats["last_enc_feat"], dom_init, update=True)
        l_div = dkb.compute_divergence_loss(diff_bank)

        model.zero_grad()
        l_div.backward()

        c1_grad_norm = sum(p.grad.abs().sum().item() for p in model.layer1.parameters() if p.grad is not None)
        c4_grad_norm = sum(p.grad.abs().sum().item() for p in model.layer4.parameters() if p.grad is not None)
        self.assertGreater(c1_grad_norm, 0.0)
        self.assertGreater(c4_grad_norm, 0.0)
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.all(torch.isfinite(p.grad)))

    def test_gpu_smoke_real_datasets(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        device = torch.device("cuda")

        # 1. Fundus Fold F1 (K=3)
        f_ds = make_balanced_subset(FundusLODODataset("F1", "train", augment=False), per_domain=2)
        f_loader = DataLoader(f_ds, batch_size=6, shuffle=False)
        f_model = DeepLabV3Plus(in_channels=3, out_channels=2, pretrained=True).to(device)
        f_dkb = DomainKnowledgeBank(num_domains=3, momentum=0.9).to(device)
        f_dkb.initialize_from_loader(f_model, f_loader, device)
        self.assertEqual(tuple(f_dkb.bank.shape), (3, 2304))

        f_model.train()
        f_dkb.train()
        imgs, _, doms, _ = next(iter(f_loader))
        _, feats = f_model(imgs.to(device), return_features=True)
        diff_bank_f = f_dkb(feats["low_level_feat"], feats["last_enc_feat"], doms.to(device), update=True)
        l_div_f = f_dkb.compute_divergence_loss(diff_bank_f)
        f_model.zero_grad()
        l_div_f.backward()
        self.assertTrue(torch.isfinite(l_div_f))

        # 2. Prostate Fold BIDMC (K=5)
        p_ds = make_balanced_subset(ProstateLODODataset("BIDMC", "train", augment=False), per_domain=2)
        p_loader = DataLoader(p_ds, batch_size=10, shuffle=False)
        p_model = DeepLabV3Plus(in_channels=3, out_channels=1, pretrained=True).to(device)
        p_dkb = DomainKnowledgeBank(num_domains=5, momentum=0.9).to(device)
        p_dkb.initialize_from_loader(p_model, p_loader, device)
        self.assertEqual(tuple(p_dkb.bank.shape), (5, 2304))

        p_model.train()
        p_dkb.train()
        p_imgs, _, p_doms, _, _ = next(iter(p_loader))
        _, p_feats = p_model(p_imgs.to(device), return_features=True)
        diff_bank_p = p_dkb(p_feats["low_level_feat"], p_feats["last_enc_feat"], p_doms.to(device), update=True)
        l_div_p = p_dkb.compute_divergence_loss(diff_bank_p)
        p_model.zero_grad()
        l_div_p.backward()
        self.assertTrue(torch.isfinite(l_div_p))

        print(
            f"\n[GPU Smoke Test] Fundus F1 (K=3) bank={tuple(f_dkb.bank.shape)} L_div={l_div_f.item():.6f} | "
            f"Prostate BIDMC (K=5) bank={tuple(p_dkb.bank.shape)} L_div={l_div_p.item():.6f}",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
