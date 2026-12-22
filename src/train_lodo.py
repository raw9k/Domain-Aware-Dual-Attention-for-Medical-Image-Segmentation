import argparse
import functools
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets import FundusLODODataset, ProstateLODODataset
from src.metrics import compute_asd_2d, compute_dice, evaluate_fundus_predictions, evaluate_prostate_predictions
from src.models import DomainAwareDualAttentionNet


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int, seed: int) -> None:
    s = seed + worker_id
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def fast_eval_dice(probs: np.ndarray, targets: np.ndarray, task: str, case_ids: list[str] | None = None) -> dict:
    """Compute exact threshold-0.5 Dice without expensive per-epoch EDT surface distances."""
    if task == "fundus":
        preds = probs >= 0.5
        gts = targets >= 0.5
        oc_dices = [compute_dice(preds[i, 0], gts[i, 0]) for i in range(preds.shape[0])]
        od_dices = [compute_dice(preds[i, 1], gts[i, 1]) for i in range(preds.shape[0])]
        oc_dice = float(np.mean(oc_dices))
        od_dice = float(np.mean(od_dices))
        return {
            "oc_dice": oc_dice,
            "od_dice": od_dice,
            "mean_dice": 0.5 * (oc_dice + od_dice),
        }

    preds = probs[:, 0] >= 0.5
    gts = targets[:, 0] >= 0.5
    slice_dices = [compute_dice(preds[i], gts[i]) for i in range(preds.shape[0])]
    case_groups = defaultdict(list)
    for i, cid in enumerate(case_ids or []):
        case_groups[cid].append((preds[i], gts[i]))
    case_dices = []
    for cid in sorted(case_groups.keys()):
        items = case_groups[cid]
        vol_pred = np.stack([x[0] for x in items], axis=0)
        vol_gt = np.stack([x[1] for x in items], axis=0)
        case_dices.append(compute_dice(vol_pred, vol_gt))
    return {
        "slice_dice": float(np.mean(slice_dices)),
        "case_dice": float(np.mean(case_dices)),
    }


def make_loaders(task: str, fold: str, batch_size: int, num_workers: int, seed: int, device: torch.device):
    ds_cls = FundusLODODataset if task == "fundus" else ProstateLODODataset
    train_ds = ds_cls(fold, split="train", augment=True)
    dkb_init_ds = ds_cls(fold, split="train", augment=False)
    val_ds = ds_cls(fold, split="val", augment=False)
    test_ds = ds_cls(fold, split="test", augment=False)

    g = torch.Generator()
    g.manual_seed(seed)
    pin = device.type == "cuda"
    persist = num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=persist,
        worker_init_fn=functools.partial(worker_init_fn, seed=seed),
        generator=g,
    )
    dkb_init_loader = DataLoader(
        dkb_init_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=persist,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_ds, val_ds, test_ds, train_loader, dkb_init_loader, val_loader, test_loader


@torch.no_grad()
def evaluate_split(
    model: DomainAwareDualAttentionNet,
    loader: DataLoader,
    device: torch.device,
    task: str,
    use_amp: bool,
    compute_full_metrics: bool = False,
    include_per_sample: bool = False,
) -> dict:
    model.eval()
    all_probs = []
    all_targets = []
    all_ids = []
    all_slice_ids = []
    total_loss = 0.0
    num_batches = 0

    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        masks = batch[1].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(images, domain_labels=None, mode="full", update_dkb=False)
            loss = F.binary_cross_entropy_with_logits(out["final_logits"], masks)
        probs = torch.sigmoid(out["final_logits"]).float().cpu().numpy()

        total_loss += float(loss.item())
        num_batches += 1
        all_probs.append(probs)
        all_targets.append(masks.cpu().numpy())
        all_ids.extend(list(batch[3]))
        if task == "prostate":
            all_slice_ids.extend([int(x) for x in batch[4]])

    probs_np = np.concatenate(all_probs, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)

    if compute_full_metrics:
        if task == "fundus":
            metrics = evaluate_fundus_predictions(probs_np, targets_np, threshold=0.5)
            pred_oc = probs_np[:, 0] >= 0.5
            pred_od = probs_np[:, 1] >= 0.5
            viol_mask = np.any(pred_oc & ~pred_od, axis=(1, 2))
            metrics["pred_nesting_violation_images"] = int(viol_mask.sum())
            metrics["pred_nesting_violation_pixels"] = int(np.sum(pred_oc & ~pred_od))
            if include_per_sample:
                gts = targets_np >= 0.5
                per_sample = []
                for i, sid in enumerate(all_ids):
                    oc_d = compute_dice(pred_oc[i], gts[i, 0])
                    od_d = compute_dice(pred_od[i], gts[i, 1])
                    oc_a, _ = compute_asd_2d(pred_oc[i], gts[i, 0])
                    od_a, _ = compute_asd_2d(pred_od[i], gts[i, 1])
                    per_sample.append({
                        "sample_id": sid,
                        "oc_dice": round(oc_d, 6),
                        "od_dice": round(od_d, 6),
                        "oc_asd": round(oc_a, 6),
                        "od_asd": round(od_a, 6),
                        "pred_nesting_violation_px": int(np.sum(pred_oc[i] & ~pred_od[i])),
                    })
                metrics["per_sample"] = per_sample
        else:
            metrics = evaluate_prostate_predictions(probs_np, targets_np, all_ids, threshold=0.5)
            if include_per_sample:
                preds = probs_np[:, 0] >= 0.5
                gts = targets_np[:, 0] >= 0.5
                per_sample = []
                for i, (cid, z) in enumerate(zip(all_ids, all_slice_ids)):
                    d = compute_dice(preds[i], gts[i])
                    a, _ = compute_asd_2d(preds[i], gts[i])
                    per_sample.append({
                        "case_id": cid,
                        "slice_idx": z,
                        "dice": round(d, 6),
                        "asd": round(a, 6),
                    })
                metrics["per_sample"] = per_sample
    else:
        metrics = fast_eval_dice(probs_np, targets_np, task, all_ids)

    metrics["loss"] = total_loss / max(num_batches, 1)
    return metrics


def save_checkpoint(path: Path, state: dict) -> None:
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(state, tmp_path)
    tmp_path.replace(path)


def run_lodo_fold(args: argparse.Namespace) -> dict:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_results_path = out_dir / "test_results.json"

    if args.resume and test_results_path.exists():
        print(f"[Resume] Found completed {test_results_path}; skipping.", flush=True)
        return json.loads(test_results_path.read_text(encoding="utf-8"))

    batch_size = args.batch_size or (8 if args.task == "fundus" else 4)
    out_channels = 2 if args.task == "fundus" else 1
    selection_key = "mean_dice" if args.task == "fundus" else "case_dice"

    train_ds, val_ds, test_ds, train_loader, dkb_init_loader, val_loader, test_loader = make_loaders(
        args.task, args.fold, batch_size, args.num_workers, args.seed, device
    )
    num_domains = len(train_ds.source_domains)

    model = DomainAwareDualAttentionNet(
        num_domains=num_domains,
        out_channels=out_channels,
        pretrained=not args.no_pretrained,
        dkb_momentum=args.dkb_momentum,
        use_dkb=args.use_dkb,
        use_ea=args.use_ea,
        use_ia=args.use_ia,
    ).to(device)

    total_epochs = args.pretrain_epochs + args.full_epochs
    start_epoch = 1
    best_val_dice = -1.0
    best_epoch = -1
    history = []
    peak_vram_overall_mb = 0.0

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr_high)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    last_ckpt_path = out_dir / "last_model.pt"
    history_path = out_dir / "history.json"
    best_ckpt_path = out_dir / "best_model.pt"

    if args.resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = int(ckpt["global_epoch"]) + 1
        best_val_dice = float(ckpt["best_val_dice"])
        best_epoch = int(ckpt["best_epoch"])
        peak_vram_overall_mb = float(ckpt.get("peak_vram_overall_mb", 0.0))
        if start_epoch > args.pretrain_epochs + 1 or ckpt["stage"] == "full":
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        print(f"[Resume] Loaded {last_ckpt_path} at epoch {start_epoch - 1}; resuming from {start_epoch}.", flush=True)

    fold_t0 = time.perf_counter()

    for global_epoch in range(start_epoch, total_epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        ep_t0 = time.perf_counter()

        if global_epoch <= args.pretrain_epochs:
            stage = "pretrain"
            model.train()
            train_loss_sum = 0.0
            n_batches = 0
            for batch in train_loader:
                images = batch[0].to(device, non_blocking=True)
                masks = batch[1].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(images, mode="pretrain")
                    loss = F.binary_cross_entropy_with_logits(out["coarse_logits"], masks)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                train_loss_sum += float(loss.item())
                n_batches += 1

            ep_time = time.perf_counter() - ep_t0
            ep_vram = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2) if device.type == "cuda" else 0.0
            peak_vram_overall_mb = max(peak_vram_overall_mb, ep_vram)

            record = {
                "global_epoch": global_epoch,
                "stage": stage,
                "lr": args.lr_high,
                "train_loss": round(train_loss_sum / max(n_batches, 1), 6),
                "epoch_time_sec": round(ep_time, 3),
                "peak_vram_mb": round(ep_vram, 2),
            }
            history.append(record)
            print(json.dumps(record), flush=True)

            if global_epoch == args.pretrain_epochs and args.use_dkb:
                model.initialize_dkb(dkb_init_loader, device)
                print(f"[Stage 2] Initialized DKB from {len(dkb_init_loader.dataset)} source samples.", flush=True)

        else:
            stage = "full"
            full_epoch = global_epoch - args.pretrain_epochs

            if full_epoch == 1:
                if args.use_dkb and not bool(model.dkb.is_initialized.item()):
                    model.initialize_dkb(dkb_init_loader, device)
                    print("[Stage 2] Initialized DKB prior to Stage 3.", flush=True)
                optimizer = torch.optim.Adam(model.parameters(), lr=args.lr_high)
                scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            current_lr = args.lr_high if full_epoch <= args.lr_switch_epoch else args.lr_low
            for pg in optimizer.param_groups:
                pg["lr"] = current_lr

            model.train()
            loss_accum = defaultdict(float)
            n_batches = 0

            for batch in train_loader:
                images = batch[0].to(device, non_blocking=True)
                masks = batch[1].to(device, non_blocking=True)
                doms = batch[2].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(images, domain_labels=doms, mode="full", update_dkb=True)
                    loss, stats = model.compute_loss(out, masks, alpha1=args.alpha1, alpha2=args.alpha2)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                for k_s, v_s in stats.items():
                    loss_accum[k_s] += v_s
                n_batches += 1

            val_metrics = evaluate_split(model, val_loader, device, args.task, use_amp, compute_full_metrics=False)
            ep_time = time.perf_counter() - ep_t0
            ep_vram = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2) if device.type == "cuda" else 0.0
            peak_vram_overall_mb = max(peak_vram_overall_mb, ep_vram)

            record = {
                "global_epoch": global_epoch,
                "full_epoch": full_epoch,
                "stage": stage,
                "lr": current_lr,
                **{f"train_{k_s}": round(v_s / max(n_batches, 1), 6) for k_s, v_s in loss_accum.items()},
                **{f"val_{k_m}": round(v_m, 6) if isinstance(v_m, float) else v_m for k_m, v_m in val_metrics.items()},
                "epoch_time_sec": round(ep_time, 3),
                "peak_vram_mb": round(ep_vram, 2),
            }
            history.append(record)
            print(json.dumps(record), flush=True)

            val_score = float(val_metrics[selection_key])
            if val_score > best_val_dice:
                best_val_dice = val_score
                best_epoch = global_epoch
                save_checkpoint(
                    best_ckpt_path,
                    {
                        "global_epoch": global_epoch,
                        "full_epoch": full_epoch,
                        "model_state_dict": model.state_dict(),
                        "val_metrics": val_metrics,
                        "config": vars(args),
                    },
                )

        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        save_checkpoint(
            last_ckpt_path,
            {
                "global_epoch": global_epoch,
                "stage": stage,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_dice": best_val_dice,
                "best_epoch": best_epoch,
                "peak_vram_overall_mb": peak_vram_overall_mb,
                "config": vars(args),
            },
        )

    total_train_time_sec = time.perf_counter() - fold_t0

    # Stage 4: Final evaluation strictly once using best validation checkpoint
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    val_full_metrics = evaluate_split(model, val_loader, device, args.task, use_amp, compute_full_metrics=True)
    test_metrics = evaluate_split(
        model, test_loader, device, args.task, use_amp, compute_full_metrics=True, include_per_sample=True
    )

    results = {
        "task": args.task,
        "fold": args.fold,
        "source_domains": train_ds.source_domains,
        "seed": args.seed,
        "device": str(device),
        "amp": use_amp,
        "batch_size": batch_size,
        "pretrain_epochs": args.pretrain_epochs,
        "full_epochs": args.full_epochs,
        "lr_high": args.lr_high,
        "lr_low": args.lr_low,
        "lr_switch_epoch": args.lr_switch_epoch,
        "alpha1": args.alpha1,
        "alpha2": args.alpha2,
        "dkb_momentum": args.dkb_momentum,
        "ablation_flags": {"use_dkb": args.use_dkb, "use_ea": args.use_ea, "use_ia": args.use_ia},
        "split_counts": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "best_epoch": best_epoch,
        "best_val_dice": best_val_dice,
        "selection_metric": selection_key,
        "val_best_full_metrics": val_full_metrics,
        "test_metrics": test_metrics,
        "total_train_time_sec": round(total_train_time_sec, 2),
        "peak_vram_mb": round(peak_vram_overall_mb, 2),
    }
    test_results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Stage 4] Final unseen target test ({args.task}/{args.fold}): {json.dumps(test_metrics)}", flush=True)
    return results


def parse_args():
    p = argparse.ArgumentParser(description="Production LODO Trainer for Domain-Aware Dual Attention")
    p.add_argument("--task", required=True, choices=["fundus", "prostate"])
    p.add_argument("--fold", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--pretrain-epochs", type=int, default=20)
    p.add_argument("--full-epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr-high", type=float, default=1e-3)
    p.add_argument("--lr-low", type=float, default=2e-4)
    p.add_argument("--lr-switch-epoch", type=int, default=20)
    p.add_argument("--alpha1", type=float, default=0.1)
    p.add_argument("--alpha2", type=float, default=0.1)
    p.add_argument("--dkb-momentum", type=float, default=0.9)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--use-dkb", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-ea", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-ia", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_lodo_fold(parse_args())
