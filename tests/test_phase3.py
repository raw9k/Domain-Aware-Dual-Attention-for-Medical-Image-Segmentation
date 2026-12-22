import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets import FundusLODODataset, ProstateLODODataset
from src.metrics import (
    compute_asd_2d,
    compute_dice,
    evaluate_fundus_predictions,
    evaluate_prostate_predictions,
)
from src.models import DeepLabV3Plus


class TestPhase3Datasets(unittest.TestCase):
    def test_fundus_splits_and_loader(self):
        for target in ["F1", "F2", "F3", "F4"]:
            tr = FundusLODODataset(target, "train", augment=False)
            va = FundusLODODataset(target, "val", augment=False)
            te = FundusLODODataset(target, "test", augment=False)

            tr_ids = {(s["domain"], s["image_id"]) for s in tr.samples}
            va_ids = {(s["domain"], s["image_id"]) for s in va.samples}
            te_ids = {(s["domain"], s["image_id"]) for s in te.samples}

            self.assertTrue(tr_ids.isdisjoint(va_ids))
            self.assertTrue(tr_ids.isdisjoint(te_ids))
            self.assertTrue(va_ids.isdisjoint(te_ids))
            self.assertEqual(set(tr.domain_to_idx.values()), {0, 1, 2})

        loader = DataLoader(FundusLODODataset("F1", "train", augment=False), batch_size=4, shuffle=False)
        imgs, msks, doms, sample_ids = next(iter(loader))
        self.assertEqual(tuple(imgs.shape), (4, 3, 256, 256))
        self.assertEqual(tuple(msks.shape), (4, 2, 256, 256))
        self.assertEqual(imgs.dtype, torch.float32)
        self.assertEqual(msks.dtype, torch.float32)
        self.assertEqual(doms.dtype, torch.long)
        self.assertTrue(torch.all((doms >= 0) & (doms < 3)))
        self.assertEqual(len(sample_ids), 4)
        # Per-image channel z-score check
        self.assertTrue(torch.allclose(imgs.mean(dim=(2, 3)), torch.zeros(4, 3), atol=1e-4))
        self.assertTrue(torch.allclose(imgs.std(dim=(2, 3), unbiased=False), torch.ones(4, 3), atol=1e-3))

        te_loader = DataLoader(FundusLODODataset("F1", "test", augment=False), batch_size=2, shuffle=False)
        _, _, te_doms, _ = next(iter(te_loader))
        self.assertTrue(torch.all(te_doms == -1))

    def test_prostate_splits_and_loader(self):
        for target in ["BIDMC", "BMC", "HK", "I2CVB", "RUNMC", "UCL"]:
            tr = ProstateLODODataset(target, "train", augment=False)
            va = ProstateLODODataset(target, "val", augment=False)
            te = ProstateLODODataset(target, "test", augment=False)

            tr_cases = {(s["domain"], s["case_id"]) for s in tr.samples}
            va_cases = {(s["domain"], s["case_id"]) for s in va.samples}
            te_cases = {(s["domain"], s["case_id"]) for s in te.samples}

            self.assertTrue(tr_cases.isdisjoint(va_cases))
            self.assertTrue(tr_cases.isdisjoint(te_cases))
            self.assertTrue(va_cases.isdisjoint(te_cases))
            self.assertEqual(set(tr.domain_to_idx.values()), {0, 1, 2, 3, 4})

        loader = DataLoader(ProstateLODODataset("BIDMC", "train", augment=False), batch_size=2, shuffle=False)
        imgs, msks, doms, case_ids, slice_ids = next(iter(loader))
        self.assertEqual(tuple(imgs.shape), (2, 3, 384, 384))
        self.assertEqual(tuple(msks.shape), (2, 1, 384, 384))
        self.assertEqual(imgs.dtype, torch.float32)
        self.assertEqual(msks.dtype, torch.float32)
        self.assertEqual(doms.dtype, torch.long)
        self.assertTrue(torch.all((doms >= 0) & (doms < 5)))
        self.assertTrue(torch.allclose(imgs[:, 0], imgs[:, 1]))
        self.assertTrue(torch.allclose(imgs[:, 0], imgs[:, 2]))
        self.assertEqual(len(case_ids), 2)
        self.assertEqual(len(slice_ids), 2)


class TestPhase3Model(unittest.TestCase):
    def test_deeplabv3plus_shapes_and_features(self):
        fundus_model = DeepLabV3Plus(in_channels=3, out_channels=2, pretrained=False).eval()
        x_f = torch.randn(2, 3, 256, 256)
        logits_f, feats_f = fundus_model(x_f, return_features=True)
        self.assertEqual(tuple(logits_f.shape), (2, 2, 256, 256))
        self.assertEqual(tuple(feats_f["low_level_feat"].shape), (2, 256, 64, 64))
        self.assertEqual(
            [tuple(t.shape) for t in feats_f["encoder_blocks"]],
            [(2, 256, 64, 64), (2, 512, 32, 32), (2, 1024, 16, 16), (2, 2048, 16, 16)],
        )
        self.assertEqual(tuple(feats_f["last_enc_feat"].shape), (2, 2048, 16, 16))
        self.assertEqual(tuple(feats_f["aspp_feat"].shape), (2, 256, 16, 16))
        self.assertEqual(tuple(feats_f["dec_feat"].shape), (2, 256, 64, 64))

        prostate_model = DeepLabV3Plus(in_channels=3, out_channels=1, pretrained=False).eval()
        x_p = torch.randn(2, 3, 384, 384)
        logits_p, feats_p = prostate_model(x_p, return_features=True)
        self.assertEqual(tuple(logits_p.shape), (2, 1, 384, 384))
        self.assertEqual(tuple(feats_p["low_level_feat"].shape), (2, 256, 96, 96))
        self.assertEqual(
            [tuple(t.shape) for t in feats_p["encoder_blocks"]],
            [(2, 256, 96, 96), (2, 512, 48, 48), (2, 1024, 24, 24), (2, 2048, 24, 24)],
        )
        self.assertEqual(tuple(feats_p["last_enc_feat"].shape), (2, 2048, 24, 24))
        self.assertEqual(tuple(feats_p["aspp_feat"].shape), (2, 256, 24, 24))
        self.assertEqual(tuple(feats_p["dec_feat"].shape), (2, 256, 96, 96))


class TestPhase3Metrics(unittest.TestCase):
    def test_dice_and_asd_exact_and_shifted(self):
        gt = np.zeros((32, 32), dtype=bool)
        gt[10:15, 10:15] = True

        # Exact match
        self.assertAlmostEqual(compute_dice(gt, gt), 1.0, places=6)
        asd_exact, empty_flag = compute_asd_2d(gt, gt)
        self.assertEqual(asd_exact, 0.0)
        self.assertFalse(empty_flag)

        # Shifted 5x5 square by +2 columns: verify exact symmetric surface distance
        pred_sq = np.zeros((32, 32), dtype=bool)
        pred_sq[10:15, 12:17] = True
        # By symmetry on 16-pixel boundary:
        # col 10 (5 px) -> nearest on pred is col 12 (dist 2.0) -> sum = 10
        # col 11 top/bot (2 px) -> nearest on pred is col 12 (dist 1.0) -> sum = 2
        # col 12..14 top/bot (6 px) -> on pred boundary (dist 0.0) -> sum = 0
        # col 14 mid (3 px, rows 11..13) -> nearest on pred is top/bot (row 10 or 14, dist 1.0) or col 16 (dist 2.0):
        #   row 11->10 (1), row 12->10/14 (2), row 13->14 (1) -> sum = 4
        # Total = 16 / 16 = 1.0 px
        asd_sq, empty_flag_sq = compute_asd_2d(pred_sq, gt)
        self.assertAlmostEqual(asd_sq, 1.0, places=6)
        self.assertFalse(empty_flag_sq)

        # Horizontal line segment shifted vertically by 3 pixels:
        # every surface pixel is exactly 3.0 px away from the other segment
        seg_a = np.zeros((32, 32), dtype=bool)
        seg_b = np.zeros((32, 32), dtype=bool)
        seg_a[10, 8:16] = True
        seg_b[13, 8:16] = True
        asd_shift, empty_flag2 = compute_asd_2d(seg_a, seg_b)
        self.assertAlmostEqual(asd_shift, 3.0, places=6)
        self.assertFalse(empty_flag2)

        # Empty prediction vs non-empty ground truth
        empty = np.zeros((32, 32), dtype=bool)
        self.assertLess(compute_dice(empty, gt), 1e-6)
        asd_empty, empty_flag3 = compute_asd_2d(empty, gt)
        self.assertAlmostEqual(asd_empty, math.hypot(32, 32), places=6)
        self.assertTrue(empty_flag3)

        # Both empty
        self.assertEqual(compute_dice(empty, empty), 1.0)
        asd_both, empty_flag4 = compute_asd_2d(empty, empty)
        self.assertEqual(asd_both, 0.0)
        self.assertFalse(empty_flag4)

    def test_aggregation_helpers(self):
        probs_f = np.zeros((2, 2, 16, 16), dtype=np.float32)
        tgts_f = np.zeros((2, 2, 16, 16), dtype=np.float32)
        probs_f[:, 0, 4:8, 4:8] = 0.9
        tgts_f[:, 0, 4:8, 4:8] = 1.0
        probs_f[:, 1, 2:10, 2:10] = 0.9
        tgts_f[:, 1, 2:10, 2:10] = 1.0
        res_f = evaluate_fundus_predictions(probs_f, tgts_f)
        self.assertAlmostEqual(res_f["mean_dice"], 1.0, places=5)
        self.assertAlmostEqual(res_f["mean_asd"], 0.0, places=5)

        probs_p = np.zeros((3, 1, 16, 16), dtype=np.float32)
        tgts_p = np.zeros((3, 1, 16, 16), dtype=np.float32)
        probs_p[:, 0, 4:10, 4:10] = 0.8
        tgts_p[:, 0, 4:10, 4:10] = 1.0
        res_p = evaluate_prostate_predictions(probs_p, tgts_p, ["C1", "C1", "C2"])
        self.assertEqual(res_p["num_slices"], 3)
        self.assertEqual(res_p["num_cases"], 2)
        self.assertAlmostEqual(res_p["case_dice"], 1.0, places=5)
        self.assertAlmostEqual(res_p["case_asd"], 0.0, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
