import csv
import json
import random
from collections import defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
FUNDUS_MANIFEST = REPO_ROOT / "manifests" / "fundus_processed_manifest.csv"
PROSTATE_MANIFEST = REPO_ROOT / "manifests" / "prostate_processed_manifest.csv"
SPLITS_DIR = REPO_ROOT / "manifests" / "splits"

FUNDUS_DOMAINS = ["F1", "F2", "F3", "F4"]
PROSTATE_DOMAINS = ["BIDMC", "BMC", "HK", "I2CVB", "RUNMC", "UCL"]
PROSTATE_SEED = 42


def load_csv(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_fundus_splits():
    rows = load_csv(FUNDUS_MANIFEST)
    folds = {}
    for target in FUNDUS_DOMAINS:
        sources = [d for d in FUNDUS_DOMAINS if d != target]
        train = [
            {
                "domain": r["domain"],
                "image_id": r["image_id"],
                "image_path": r["image_path"],
                "mask_path": r["mask_path"],
            }
            for r in rows
            if r["domain"] in sources and r["partition"] == "train"
        ]
        val = [
            {
                "domain": r["domain"],
                "image_id": r["image_id"],
                "image_path": r["image_path"],
                "mask_path": r["mask_path"],
            }
            for r in rows
            if r["domain"] in sources and r["partition"] == "test"
        ]
        test = [
            {
                "domain": r["domain"],
                "image_id": r["image_id"],
                "image_path": r["image_path"],
                "mask_path": r["mask_path"],
            }
            for r in rows
            if r["domain"] == target and r["partition"] == "test"
        ]

        tr_keys = {(x["domain"], x["image_id"]) for x in train}
        va_keys = {(x["domain"], x["image_id"]) for x in val}
        te_keys = {(x["domain"], x["image_id"]) for x in test}

        assert tr_keys.isdisjoint(va_keys), f"Overlap train/val in {target}"
        assert tr_keys.isdisjoint(te_keys), f"Overlap train/test in {target}"
        assert va_keys.isdisjoint(te_keys), f"Overlap val/test in {target}"
        assert all(x["domain"] != target for x in train + val), f"Target leaked into train/val in {target}"
        assert all(x["domain"] == target for x in test), f"Non-target in test in {target}"

        folds[target] = {
            "target_domain": target,
            "source_domains": sources,
            "counts": {
                "train": len(train),
                "val": len(val),
                "test": len(test),
            },
            "train": train,
            "val": val,
            "test": test,
        }

    out = {
        "protocol": "LODO with source train/test for train/val and target test for final evaluation (zero target leakage)",
        "folds": folds,
    }
    out_path = SPLITS_DIR / "fundus_lodo_splits.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


def build_prostate_splits():
    rows = load_csv(PROSTATE_MANIFEST)
    cases_by_domain = defaultdict(set)
    for r in rows:
        cases_by_domain[r["domain"]].add(r["case_id"])

    folds = {}
    for target in PROSTATE_DOMAINS:
        sources = [d for d in PROSTATE_DOMAINS if d != target]
        target_cases = sorted(cases_by_domain[target])
        shuffled = list(target_cases)
        random.Random(PROSTATE_SEED).shuffle(shuffled)
        n_val = round(0.2 * len(target_cases))
        val_cases = sorted(shuffled[:n_val])
        test_cases = sorted(shuffled[n_val:])

        assert set(val_cases).isdisjoint(set(test_cases)), f"Case leakage in {target}"
        assert len(val_cases) + len(test_cases) == len(target_cases)

        train = [
            {
                "domain": r["domain"],
                "case_id": r["case_id"],
                "slice_idx": int(r["slice_idx"]),
                "image_path": r["image_path"],
                "mask_path": r["mask_path"],
            }
            for r in rows
            if r["domain"] in sources
        ]
        val = [
            {
                "domain": r["domain"],
                "case_id": r["case_id"],
                "slice_idx": int(r["slice_idx"]),
                "image_path": r["image_path"],
                "mask_path": r["mask_path"],
            }
            for r in rows
            if r["domain"] == target and r["case_id"] in val_cases
        ]
        test = [
            {
                "domain": r["domain"],
                "case_id": r["case_id"],
                "slice_idx": int(r["slice_idx"]),
                "image_path": r["image_path"],
                "mask_path": r["mask_path"],
            }
            for r in rows
            if r["domain"] == target and r["case_id"] in test_cases
        ]

        assert all(x["domain"] != target for x in train)
        assert {(x["domain"], x["case_id"]) for x in val}.isdisjoint({(x["domain"], x["case_id"]) for x in test})
        assert len(train) + len(val) + len(test) == len(rows)

        folds[target] = {
            "target_domain": target,
            "source_domains": sources,
            "seed": PROSTATE_SEED,
            "val_cases": val_cases,
            "test_cases": test_cases,
            "counts": {
                "val_cases": len(val_cases),
                "test_cases": len(test_cases),
                "train_slices": len(train),
                "val_slices": len(val),
                "test_slices": len(test),
            },
            "train": train,
            "val": val,
            "test": test,
        }

    out = {
        "protocol": "LODO with source-domain training and target-domain patient/case-level 20%/80% val/test split (val for checkpoint selection only)",
        "seed": PROSTATE_SEED,
        "folds": folds,
    }
    out_path = SPLITS_DIR / "prostate_lodo_splits.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out


def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    build_fundus_splits()
    build_prostate_splits()


if __name__ == "__main__":
    main()
