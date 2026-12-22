import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets import FundusLODODataset, ProstateLODODataset
from src.metrics import evaluate_fundus_predictions, evaluate_prostate_predictions
from src.models import DeepLabV3Plus


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_worker_init_fn(seed: int):
    def _init_fn(worker_id: int) -> None:
        s = seed + worker_id
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
    return _init_fn


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in loader:
        images, masks = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    task: str,
    use_amp: bool,
) -> tuple[float, dict]:
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_probs = []
    all_targets = []
    all_case_ids = []

    for batch in loader:
        images, masks = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)
        probs = torch.sigmoid(logits).float().cpu().numpy()

        total_loss += float(loss.item())
        num_batches += 1
        all_probs.append(probs)
        all_targets.append(masks.cpu().numpy())
        if task == "prostate":
            all_case_ids.extend(list(batch[3]))

    probs_np = np.concatenate(all_probs, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)

    if task == "fundus":
        metrics = evaluate_fundus_predictions(probs_np, targets_np, threshold=0.5)
    else:
        metrics = evaluate_prostate_predictions(probs_np, targets_np, all_case_ids, threshold=0.5)

    metrics["val_loss"] = total_loss / max(num_batches, 1)
    return metrics["val_loss"], metrics


def run_training(args: argparse.Namespace) -> dict:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    if args.task == "fundus":
        train_ds = FundusLODODataset(args.target_domain, split="train", augment=True)
        val_ds = FundusLODODataset(args.target_domain, split="val", augment=False)
        out_channels = 2
        batch_size = args.batch_size or 8
        selection_key = "mean_dice"
    else:
        train_ds = ProstateLODODataset(args.target_domain, split="train", augment=True)
        val_ds = ProstateLODODataset(args.target_domain, split="val", augment=False)
        out_channels = 1
        batch_size = args.batch_size or 4
        selection_key = "case_dice"

    g = torch.Generator()
    g.manual_seed(args.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=make_worker_init_fn(args.seed),
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = DeepLabV3Plus(in_channels=3, out_channels=out_channels, pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device, use_amp)
        _, val_metrics = validate(model, val_loader, criterion, device, args.task, use_amp)

        elapsed = time.perf_counter() - t0
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
            if device.type == "cuda"
            else 0.0
        )

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "epoch_time_sec": round(elapsed, 3),
            "peak_vram_mb": round(peak_vram_mb, 2),
            **{k: round(v, 6) if isinstance(v, float) else v for k, v in val_metrics.items()},
        }
        history.append(record)

        score = float(val_metrics[selection_key])
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "config": vars(args),
                },
                out_dir / "best_model.pt",
            )

        print(json.dumps(record), flush=True)

    summary = {
        "task": args.task,
        "target_domain": args.target_domain,
        "device": str(device),
        "amp": use_amp,
        "batch_size": batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "best_epoch_score": best_score,
        "selection_metric": selection_key,
        "history": history,
    }
    (out_dir / "history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args():
    p = argparse.ArgumentParser(description="Phase 3 Baseline DeepLabv3+ Training & Validation Harness")
    p.add_argument("--task", required=True, choices=["fundus", "prostate"])
    p.add_argument("--target-domain", required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--output-dir", required=True)
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
