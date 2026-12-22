import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_JSON = REPO_ROOT / "manifests" / "splits" / "fundus_lodo_splits.json"


class FundusLODODataset(Dataset):
    """Dataset reading preprocessed 256x256 fundus images and 2-ch masks from LODO splits."""

    def __init__(
        self,
        target_domain: str,
        split: str,
        split_json: Path | str = DEFAULT_SPLIT_JSON,
        repo_root: Path | str = REPO_ROOT,
        augment: bool | None = None,
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split: {split}")

        self.repo_root = Path(repo_root)
        self.target_domain = target_domain
        self.split = split
        self.augment = (split == "train") if augment is None else augment

        data = json.loads(Path(split_json).read_text(encoding="utf-8"))
        fold = data["folds"][target_domain]
        self.source_domains = sorted(fold["source_domains"])
        self.domain_to_idx = {d: i for i, d in enumerate(self.source_domains)}
        self.samples = fold[split]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        img_path = self.repo_root / item["image_path"]
        msk_path = self.repo_root / item["mask_path"]

        with Image.open(img_path) as im:
            img_np = np.asarray(im.convert("RGB"), dtype=np.float32)  # (H, W, 3)
        img_chw = np.transpose(img_np, (2, 0, 1))  # (3, H, W)
        msk_chw = np.load(msk_path).astype(np.float32)  # (2, H, W)

        if self.augment:
            if torch.rand(1).item() < 0.5:
                img_chw = img_chw[:, :, ::-1].copy()
                msk_chw = msk_chw[:, :, ::-1].copy()
            if torch.rand(1).item() < 0.5:
                img_chw = img_chw[:, ::-1, :].copy()
                msk_chw = msk_chw[:, ::-1, :].copy()

        # Per-image channel z-score normalization
        mean = img_chw.mean(axis=(1, 2), keepdims=True)
        std = img_chw.std(axis=(1, 2), keepdims=True)
        img_norm = (img_chw - mean) / (std + 1e-8)

        domain_label = self.domain_to_idx.get(item["domain"], -1)
        sample_id = f"{item['domain']}_{item['image_id']}"

        return (
            torch.from_numpy(np.ascontiguousarray(img_norm)),
            torch.from_numpy(np.ascontiguousarray(msk_chw)),
            torch.tensor(domain_label, dtype=torch.long),
            sample_id,
        )
