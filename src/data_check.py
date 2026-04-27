"""Dataset pairing, integrity checking, and split generation."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.dataset import save_split_ids
from src.utils import build_stem_index, list_images, read_image, resolve_path, save_json


def inspect_dataset(images_dir: str | Path, masks_dir: str | Path, strict_size_match: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Inspect image and mask pairs and return a detailed report."""
    image_index, image_duplicates = build_stem_index(images_dir)
    mask_index, mask_duplicates = build_stem_index(masks_dir)
    all_sample_ids = sorted(set(image_index) | set(mask_index))
    rows: list[dict[str, object]] = []
    valid_ids: list[str] = []

    for sample_id in all_sample_ids:
        row: dict[str, object] = {
            "sample_id": sample_id,
            "image_path": str(image_index.get(sample_id, "")),
            "mask_path": str(mask_index.get(sample_id, "")),
            "image_exists": sample_id in image_index,
            "mask_exists": sample_id in mask_index,
            "image_corrupted": False,
            "mask_corrupted": False,
            "image_size": "",
            "mask_size": "",
            "size_match": False,
            "duplicate_image_name": sample_id in image_duplicates,
            "duplicate_mask_name": sample_id in mask_duplicates,
            "valid_for_training": False,
            "note": "",
        }

        notes: list[str] = []
        image_shape = None
        mask_shape = None

        if row["image_exists"]:
            try:
                image_shape = read_image(image_index[sample_id], color=True).shape[:2]
                row["image_size"] = f"{image_shape[1]}x{image_shape[0]}"
            except Exception as exc:  # noqa: BLE001
                row["image_corrupted"] = True
                notes.append(f"image_error: {exc}")
        else:
            notes.append("missing_image")

        if row["mask_exists"]:
            try:
                mask_shape = read_image(mask_index[sample_id], color=False).shape[:2]
                row["mask_size"] = f"{mask_shape[1]}x{mask_shape[0]}"
            except Exception as exc:  # noqa: BLE001
                row["mask_corrupted"] = True
                notes.append(f"mask_error: {exc}")
        else:
            notes.append("missing_mask")

        if image_shape is not None and mask_shape is not None:
            row["size_match"] = image_shape == mask_shape
            if not row["size_match"]:
                notes.append("size_mismatch")

        is_valid = bool(
            row["image_exists"]
            and row["mask_exists"]
            and not row["image_corrupted"]
            and not row["mask_corrupted"]
            and (row["size_match"] or not strict_size_match)
        )
        row["valid_for_training"] = is_valid
        row["note"] = "; ".join(notes)
        if is_valid:
            valid_ids.append(sample_id)
        rows.append(row)

    return pd.DataFrame(rows), valid_ids


def create_splits(
    sample_ids: list[str],
    splits_dir: str | Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[str]]:
    """Create deterministic train/val/test splits."""
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    ratios_sum = train_ratio + val_ratio + test_ratio
    if ratios_sum <= 0:
        raise ValueError("The sum of train/val/test ratios must be positive.")
    train_ratio /= ratios_sum
    val_ratio /= ratios_sum
    test_ratio /= ratios_sum

    if not sample_ids:
        splits = {"train": [], "val": [], "test": []}
    elif len(sample_ids) < 3:
        splits = {"train": sample_ids, "val": [], "test": []}
    else:
        train_val_ids, test_ids = train_test_split(sample_ids, test_size=test_ratio, random_state=seed, shuffle=True)
        adjusted_val_ratio = val_ratio / max(train_ratio + val_ratio, 1e-8)
        train_ids, val_ids = train_test_split(
            train_val_ids,
            test_size=adjusted_val_ratio,
            random_state=seed,
            shuffle=True,
        )
        splits = {"train": sorted(train_ids), "val": sorted(val_ids), "test": sorted(test_ids)}

    for split_name, ids in splits.items():
        save_split_ids(ids, splits_dir / f"{split_name}.txt")
    return splits


def run_data_check(
    images_dir: str | Path,
    masks_dir: str | Path,
    reports_dir: str | Path,
    splits_dir: str | Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42,
    strict_size_match: bool = False,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Run integrity checks and persist reports."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_df, valid_ids = inspect_dataset(images_dir, masks_dir, strict_size_match=strict_size_match)
    splits = create_splits(valid_ids, splits_dir, train_ratio, val_ratio, test_ratio, seed)
    summary = {
        "total_images_found": len(list_images(images_dir)),
        "total_masks_found": len(list_images(masks_dir)),
        "paired_samples": int(report_df["image_exists"].astype(int).mul(report_df["mask_exists"].astype(int)).sum()),
        "valid_for_training": len(valid_ids),
        "missing_images": int((~report_df["image_exists"]).sum()),
        "missing_masks": int((~report_df["mask_exists"]).sum()),
        "corrupted_images": int(report_df["image_corrupted"].sum()),
        "corrupted_masks": int(report_df["mask_corrupted"].sum()),
        "size_mismatch": int((~report_df["size_match"] & report_df["image_exists"] & report_df["mask_exists"]).sum()),
        "splits": {key: len(value) for key, value in splits.items()},
    }

    report_df.to_csv(reports_dir / "data_check_report.csv", index=False, encoding="utf-8-sig")
    save_json(summary, reports_dir / "data_check_summary.json")
    return report_df, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check segmentation dataset consistency and create train/val/test splits.")
    parser.add_argument("--images-dir", type=str, default="data/images", help="Directory that stores input images.")
    parser.add_argument("--masks-dir", type=str, default="data/masks", help="Directory that stores mask images.")
    parser.add_argument("--reports-dir", type=str, default="data/reports", help="Directory to save check reports.")
    parser.add_argument("--splits-dir", type=str, default="data/splits", help="Directory to save split txt files.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Training split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--strict-size-match",
        action="store_true",
        help="Mark size mismatched image-mask pairs as invalid for training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report_df, summary = run_data_check(
        images_dir=resolve_path(args.images_dir),
        masks_dir=resolve_path(args.masks_dir),
        reports_dir=resolve_path(args.reports_dir),
        splits_dir=resolve_path(args.splits_dir),
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        strict_size_match=args.strict_size_match,
    )
    print(report_df.head().to_string(index=False))
    print("\nSummary:")
    for key, value in summary.items():
        print(f"- {key}: {value}")


if __name__ == "__main__":
    main()
