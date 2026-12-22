import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_JSON = REPO_ROOT / "manifests" / "splits" / "prostate_lodo_splits.json"


class ProstateLODODataset(Dataset):
    """Dataset reading preprocessed 384x384 z-scored prostate MRI slices from LODO splits."""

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
        img_2d = np.load(self.repo_root / item["image_path"]).astype(np.float32)  # (384, 384)
        msk_2d = np.load(self.repo_root / item["mask_path"]).astype(np.float32)   # (384, 384)

        if self.augment:
            if torch.rand(1).item() < 0.5:
                img_2d = img_2d[:, ::-1].copy()
                msk_2d = msk_2d[:, ::-1].copy()
            if torch.rand(1).item() < 0.5:
                img_2d = img_2d[::-1, :].copy()
                msk_2d = msk_2d[::-1, :].copy()

        img_3ch = np.repeat(img_2d[None, :, :], 3, axis=0)  # (3, 384, 384)
        msk_1ch = msk_2d[None, :, :]  # (1, 384, 384)

        domain_label = self.domain_to_idx.get(item["domain"], -1)
        case_id = item["case_id"]
        slice_id = int(item["slice_idx"])

        return (
            torch.from_numpy(np.ascontiguousarray(img_3ch)),
            torch.from_numpy(np.ascontiguousarray(msk_1ch)),
            torch.tensor(domain_label, dtype=torch.long),
            case_id,
            slice_id,
        )
