"""Evaluation entry for trained segmentation models."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset import SegmentationDataset, load_split_ids
from src.infer import load_model_and_metadata
from src.utils import (
    colorize_mask,
    compute_confusion_matrix,
    compute_metrics_from_confusion,
    ensure_dir,
    format_metrics,
    get_device,
    resolve_path,
    save_json,
    write_image,
)
from src.visualize import save_visualization_assets


@torch.inference_mode()
def evaluate(
    data_loader: DataLoader,
    model: torch.nn.Module,
    num_classes: int,
    threshold: float,
    device: torch.device,
    output_dir: str | Path,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Evaluate the model over the supplied dataloader."""
    output_dir = Path(output_dir)
    pred_dir = ensure_dir(output_dir / "pred_masks")
    vis_dir = ensure_dir(output_dir / "visualizations")

    confusion = None
    for batch in data_loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        logits = model(images)

        if logits.shape[1] == 1:
            predictions = (torch.sigmoid(logits) > threshold).long().squeeze(1)
        else:
            predictions = torch.argmax(logits, dim=1)

        pred_np = predictions.cpu().numpy()
        gt_np = masks.cpu().numpy()
        images_np = (images.cpu().numpy().transpose(0, 2, 3, 1) * 255.0).clip(0, 255).astype("uint8")

        for idx, sample_id in enumerate(batch["sample_id"]):
            sample_confusion = compute_confusion_matrix(pred_np[idx], gt_np[idx], num_classes=num_classes)
            confusion = sample_confusion if confusion is None else confusion + sample_confusion

            measurements = []
            save_visualization_assets(
                image_rgb=images_np[idx],
                mask=pred_np[idx],
                measurements=measurements,
                output_dir=vis_dir,
                sample_id=str(sample_id),
                num_classes=num_classes,
            )
            pred_mask_rgb = colorize_mask(pred_np[idx], num_classes=num_classes)
            write_image(pred_dir / f"{sample_id}_pred.png", pred_mask_rgb[:, :, ::-1])

    if confusion is None:
        raise RuntimeError("Evaluation dataset is empty.")

    summary, per_class = compute_metrics_from_confusion(confusion, num_classes=num_classes)
    return summary, per_class


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained segmentation checkpoint.")
    parser.add_argument("--images-dir", type=str, default="data/images", help="Image directory.")
    parser.add_argument("--masks-dir", type=str, default="data/masks", help="Mask directory.")
    parser.add_argument("--split-file", type=str, default="data/splits/test.txt", help="TXT file with sample ids.")
    parser.add_argument("--weights", type=str, default="models/best_unet.pth", help="Checkpoint path.")
    parser.add_argument("--model", type=str, default="unet", choices=["unet", "deeplabv3", "deeplabv3plus"], help="Model name.")
    parser.add_argument("--num-classes", type=int, default=1, help="1 for binary segmentation, N for multi-class.")
    parser.add_argument("--image-size", type=int, default=512, help="Resize size during evaluation.")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="Dataloader workers. Use 0 on Windows if needed.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Binary threshold.")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, or cuda:0.")
    parser.add_argument("--output-dir", type=str, default="outputs/eval", help="Output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images_dir = resolve_path(args.images_dir)
    masks_dir = resolve_path(args.masks_dir)
    split_file = resolve_path(args.split_file)
    output_dir = resolve_path(args.output_dir)
    ensure_dir(output_dir)

    sample_ids = load_split_ids(split_file)
    if not sample_ids:
        raise RuntimeError("The evaluation split is empty. Please run data_check.py first.")

    device = get_device(args.device)
    model, metadata = load_model_and_metadata(
        weights_path=resolve_path(args.weights),
        model_name=args.model,
        num_classes=args.num_classes,
        image_size=args.image_size,
        device=device,
    )
    if model is None:
        raise FileNotFoundError("Evaluation requires a valid trained checkpoint. Heuristic fallback is disabled here.")

    dataset = SegmentationDataset(
        sample_ids=sample_ids,
        images_dir=images_dir,
        masks_dir=masks_dir,
        image_size=int(metadata["image_size"]),
        num_classes=int(metadata["num_classes"]),
        augment=False,
    )
    data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    summary, per_class = evaluate(
        data_loader=data_loader,
        model=model,
        num_classes=int(metadata["num_classes"]),
        threshold=args.threshold,
        device=device,
        output_dir=output_dir,
    )

    pd.DataFrame([summary]).to_csv(output_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_class).to_csv(output_dir / "metrics_per_class.csv", index=False, encoding="utf-8-sig")
    save_json(summary, output_dir / "metrics_summary.json")
    save_json({"per_class": per_class}, output_dir / "metrics_per_class.json")

    print(metadata["note"])
    print(format_metrics(summary))


if __name__ == "__main__":
    main()
