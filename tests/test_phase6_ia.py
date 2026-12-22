import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets import FundusLODODataset, ProstateLODODataset
from src.models import DomainAwareDualAttentionNet, IntrinsicAttention


def make_balanced_subset(dataset, per_domain: int = 3) -> Subset:
    by_dom = {}
    for idx, item in enumerate(dataset.samples):
        by_dom.setdefault(item["domain"], []).append(idx)
    chosen = []
    for d in sorted(by_dom.keys()):
        chosen.extend(by_dom[d][:per_domain])
    return Subset(dataset, chosen)


class TestPhase6IAAndFullNet(unittest.TestCase):
    def test_ia_internals_bounds_and_shapes(self):
        ia = IntrinsicAttention(in_channels=256, mid_channels=128)
        f = torch.randn(2, 256, 64, 64)
        coarse_low = torch.randn(2, 1, 64, 64)
        out, internals = ia(f, coarse_low, return_internals=True)

        self.assertEqual(tuple(out.shape), (2, 1, 64, 64))
        m_f, m_b, m_bd = internals["m_f"], internals["m_b"], internals["m_bd"]
        self.assertEqual(tuple(m_f.shape), (2, 1, 64, 64))
        self.assertEqual(tuple(m_b.shape), (2, 1, 64, 64))
        self.assertEqual(tuple(m_bd.shape), (2, 1, 64, 64))

        self.assertTrue(torch.all((m_f >= 0.0) & (m_f <= 0.5)))
        self.assertTrue(torch.all((m_b >= 0.0) & (m_b <= 0.5)))
        self.assertTrue(torch.all((m_bd >= 0.0) & (m_bd <= 1.0)))

        self.assertEqual(tuple(internals["E"].shape), (2, 3, 256))
        self.assertEqual(tuple(internals["s"].shape), (2, 64 * 64, 3))
        self.assertTrue(torch.allclose(internals["s"].sum(dim=-1), torch.ones(2, 64 * 64), atol=1e-5))

    def test_full_net_modes_freezing_truncation_and_gradients(self):
        # Fundus (K=3, out_channels=2, 256x256)
        net_f = DomainAwareDualAttentionNet(num_domains=3, out_channels=2, pretrained=False)
        x_f = torch.randn(3, 3, 256, 256)
        y_f = torch.randint(0, 2, (3, 2, 256, 256)).float()
        dom_f = torch.tensor([0, 1, 2], dtype=torch.long)

        # Pretrain mode
        pre_out = net_f(x_f, mode="pretrain")
        self.assertEqual(tuple(pre_out["coarse_logits"].shape), (3, 2, 256, 256))
        self.assertEqual(tuple(pre_out["final_logits"].shape), (3, 2, 256, 256))

        # Initialize DKB
        init_loader = DataLoader(TensorDataset(x_f, y_f, dom_f), batch_size=3)
        net_f.initialize_dkb(init_loader, torch.device("cpu"))

        # Full mode + full backward gradient check (encoder, DKB, EA, ASPP/decoder, ia_oc, ia_od)
        net_f.train()
        out_f = net_f(x_f, domain_labels=dom_f, mode="full")
        self.assertEqual(tuple(out_f["coarse_logits"].shape), (3, 2, 256, 256))
        self.assertEqual(tuple(out_f["final_logits"].shape), (3, 2, 256, 256))

        # Verify strict EA gradient truncation on L_cla alone
        net_f.zero_grad()
        out_f["l_cla"].backward(retain_graph=True)
        fc_grad = sum(p.grad.abs().sum().item() for p in net_f.ea.fc.parameters() if p.grad is not None)
        enc_grad_from_cla = sum(p.grad.abs().sum().item() for p in net_f.backbone.layer1.parameters() if p.grad is not None)
        self.assertGreater(fc_grad, 0.0)
        self.assertEqual(enc_grad_from_cla, 0.0)

        # Verify full L_all backward flows finite non-zero gradients to all components
        net_f.zero_grad()
        l_all, _ = net_f.compute_loss(out_f, y_f)
        l_all.backward()
        for mod_name, mod in [
            ("backbone.layer1", net_f.backbone.layer1),
            ("backbone.layer4", net_f.backbone.layer4),
            ("backbone.aspp", net_f.backbone.aspp),
            ("backbone.decoder", net_f.backbone.decoder),
            ("ea.proj", net_f.ea.proj),
            ("ea.fc", net_f.ea.fc),
            ("ia_oc", net_f.ia_oc),
            ("ia_od", net_f.ia_od),
        ]:
            gnorm = sum(p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None)
            self.assertGreater(gnorm, 0.0, f"Expected non-zero grad for {mod_name}")
            for p in mod.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.all(torch.isfinite(p.grad)), f"Non-finite grad in {mod_name}")

        # Eval mode freezes DKB strictly
        bank_before = net_f.dkb.bank.clone()
        net_f.eval()
        with torch.no_grad():
            _ = net_f(x_f * 10.0, domain_labels=None, mode="full", update_dkb=True)
        self.assertTrue(torch.equal(bank_before, net_f.dkb.bank))

        # Prostate shape check (K=5, out_channels=1, 384x384)
        net_p = DomainAwareDualAttentionNet(num_domains=5, out_channels=1, pretrained=False)
        x_p = torch.randn(2, 3, 384, 384)
        dom_p = torch.tensor([0, 1], dtype=torch.long)
        init_p = DataLoader(
            TensorDataset(torch.randn(5, 3, 384, 384), torch.zeros(5, 1, 384, 384), torch.arange(5)),
            batch_size=5,
        )
        net_p.initialize_dkb(init_p, torch.device("cpu"))
        net_p.train()
        out_p = net_p(x_p, domain_labels=dom_p, mode="full")
        self.assertEqual(tuple(out_p["coarse_logits"].shape), (2, 1, 384, 384))
        self.assertEqual(tuple(out_p["final_logits"].shape), (2, 1, 384, 384))

    def test_ablation_flags(self):
        x = torch.randn(2, 3, 128, 128)
        y = torch.randint(0, 2, (2, 2, 128, 128)).float()
        dom = torch.tensor([0, 1], dtype=torch.long)

        # use_ia=False -> final_logits == coarse_logits
        net_no_ia = DomainAwareDualAttentionNet(num_domains=3, out_channels=2, pretrained=False, use_ia=False)
        net_no_ia.initialize_dkb(DataLoader(TensorDataset(torch.randn(3, 3, 128, 128), torch.zeros(3, 2, 128, 128), torch.arange(3)), batch_size=3), torch.device("cpu"))
        out1 = net_no_ia(x, dom, mode="full")
        self.assertTrue(torch.equal(out1["coarse_logits"], out1["final_logits"]))
        l1, _ = net_no_ia.compute_loss(out1, y)
        l1.backward()

        # use_ea=False -> v is None, l_cla == 0
        net_no_ea = DomainAwareDualAttentionNet(num_domains=3, out_channels=2, pretrained=False, use_ea=False)
        net_no_ea.initialize_dkb(DataLoader(TensorDataset(torch.randn(3, 3, 128, 128), torch.zeros(3, 2, 128, 128), torch.arange(3)), batch_size=3), torch.device("cpu"))
        out2 = net_no_ea(x, dom, mode="full")
        self.assertIsNone(out2["v"])
        self.assertEqual(float(out2["l_cla"].item()), 0.0)
        l2, _ = net_no_ea.compute_loss(out2, y)
        l2.backward()

        # use_dkb=False -> l_div == 0, bank untouched
        net_no_dkb = DomainAwareDualAttentionNet(num_domains=3, out_channels=2, pretrained=False, use_dkb=False)
        bank_before = net_no_dkb.dkb.bank.clone()
        out3 = net_no_dkb(x, dom, mode="full")
        self.assertEqual(float(out3["l_div"].item()), 0.0)
        self.assertTrue(torch.equal(bank_before, net_no_dkb.dkb.bank))
        l3, _ = net_no_dkb.compute_loss(out3, y)
        l3.backward()

    def test_gpu_full_network_sanity_check(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        device = torch.device("cuda")

        configs = [
            ("Fundus F1 (bs=8)", FundusLODODataset("F1", "train", augment=False), 3, 2, 8, 4),
            ("Prostate BIDMC (bs=4)", ProstateLODODataset("BIDMC", "train", augment=False), 5, 1, 4, 2),
        ]

        reports = []
        for label, ds, k, out_ch, bs, per_dom in configs:
            sub = make_balanced_subset(ds, per_domain=per_dom)
            init_loader = DataLoader(sub, batch_size=bs, shuffle=False)
            train_loader = DataLoader(sub, batch_size=bs, shuffle=True, drop_last=True)

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

            model = DomainAwareDualAttentionNet(num_domains=k, out_channels=out_ch, pretrained=True).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            scaler = torch.amp.GradScaler("cuda")

            # 1 pretrain step
            model.train()
            batch0 = next(iter(train_loader))
            imgs0, masks0 = batch0[0].to(device), batch0[1].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                pre_out = model(imgs0, mode="pretrain")
                pre_loss = F.binary_cross_entropy_with_logits(pre_out["coarse_logits"], masks0)
            scaler.scale(pre_loss).backward()
            scaler.step(opt)
            scaler.update()

            # Initialize DKB
            model.initialize_dkb(init_loader, device)
            self.assertTrue(bool(model.dkb.is_initialized.item()))

            # 2 full-network training steps
            model.train()
            step_stats = []
            it = iter(train_loader)
            for _ in range(2):
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(train_loader)
                    batch = next(it)
                imgs, masks, doms = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    out = model(imgs, domain_labels=doms, mode="full", update_dkb=True)
                    loss, stats = model.compute_loss(out, masks, alpha1=0.1, alpha2=0.1)
                self.assertTrue(torch.isfinite(loss))
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                step_stats.append(stats)

            peak_vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
            reports.append(
                f"{label}: pre_loss={pre_loss.item():.4f} | "
                f"step1_all={step_stats[0]['l_all']:.4f} | "
                f"step2_all={step_stats[1]['l_all']:.4f} (seg={step_stats[1]['l_seg']:.4f}, "
                f"cla={step_stats[1]['l_cla']:.4f}, div={step_stats[1]['l_div']:.4f}) | "
                f"peak_vram={peak_vram_mb:.2f} MB"
            )
            del model, opt, scaler
            torch.cuda.empty_cache()

        print("\n[Phase 6 GPU Sanity]\n  " + "\n  ".join(reports), flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
