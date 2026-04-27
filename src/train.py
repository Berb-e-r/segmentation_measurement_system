"""Training entry point for U-Net and DeepLabV3 segmentation models."""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data_check import run_data_check
from src.dataset import SegmentationDataset, load_split_ids
from src.model_factory import build_model
from src.utils import (
    compute_confusion_matrix,
    compute_metrics_from_confusion,
    ensure_dir,
    format_metrics,
    get_device,
    plot_training_history,
    resolve_path,
    save_json,
    set_seed,
)


def compute_loss(logits: torch.Tensor, masks: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Combined BCE/CE and Dice loss for segmentation."""
    smooth = 1e-6
    if num_classes == 1:
        target = masks.float().unsqueeze(1)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        probs = torch.sigmoid(logits)
        intersection = (probs * target).sum(dim=(0, 2, 3))
        union = probs.sum(dim=(0, 2, 3)) + target.sum(dim=(0, 2, 3))
        dice_loss = 1.0 - ((2.0 * intersection + smooth) / (union + smooth)).mean()
        return bce + dice_loss

    ce = F.cross_entropy(logits, masks)
    probs = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(masks, num_classes=num_classes).permute(0, 3, 1, 2).float()
    intersection = (probs * one_hot).sum(dim=(0, 2, 3))
    union = probs.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    dice_loss = 1.0 - ((2.0 * intersection + smooth) / (union + smooth)).mean()
    return ce + dice_loss


def run_epoch(
    model: torch.nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    num_classes: int,
    threshold: float,
) -> tuple[float, dict[str, float]]:
    """Run one training or validation epoch."""
    is_training = optimizer is not None
    model.train(is_training)
    epoch_loss = 0.0
    confusion = None

    context = torch.enable_grad() if is_training else torch.inference_mode()
    with context:
        for batch in data_loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            logits = model(images)
            loss = compute_loss(logits, masks, num_classes=num_classes)

            if is_training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            epoch_loss += loss.item() * images.size(0)

            if logits.shape[1] == 1:
                predictions = (torch.sigmoid(logits) > threshold).long().squeeze(1)
            else:
                predictions = torch.argmax(logits, dim=1)
            batch_confusion = None
            for pred_mask, gt_mask in zip(predictions.cpu().numpy(), masks.cpu().numpy(), strict=True):
                cm = compute_confusion_matrix(pred_mask, gt_mask, num_classes=num_classes)
                batch_confusion = cm if batch_confusion is None else batch_confusion + cm
            confusion = batch_confusion if confusion is None else confusion + batch_confusion

    average_loss = epoch_loss / max(len(data_loader.dataset), 1)
    metrics, _ = compute_metrics_from_confusion(confusion, num_classes=num_classes)
    return average_loss, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a segmentation model for image measurement tasks.")
    parser.add_argument("--images-dir", type=str, default="data/images", help="Image directory.")
    parser.add_argument("--masks-dir", type=str, default="data/masks", help="Mask directory.")
    parser.add_argument("--splits-dir", type=str, default="data/splits", help="Directory storing split txt files.")
    parser.add_argument("--reports-dir", type=str, default="data/reports", help="Directory storing data reports.")
    parser.add_argument("--model", type=str, default="unet", choices=["unet", "deeplabv3", "deeplabv3plus"], help="Model name.")
    parser.add_argument("--num-classes", type=int, default=1, help="1 for binary segmentation, N for multi-class.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--image-size", type=int, default=512, help="Training image size.")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, or cuda:0.")
    parser.add_argument("--num-workers", type=int, default=0, help="Dataloader workers. Use 0 on Windows if needed.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Binary threshold.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Training split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test split ratio.")
    parser.add_argument("--experiment-name", type=str, default="", help="Optional experiment name.")
    parser.add_argument("--strict-size-match", action="store_true", help="Reject mismatched image/mask size pairs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    images_dir = resolve_path(args.images_dir)
    masks_dir = resolve_path(args.masks_dir)
    splits_dir = resolve_path(args.splits_dir)
    reports_dir = resolve_path(args.reports_dir)
    models_dir = ensure_dir(resolve_path("models"))
    train_output_dir = ensure_dir(resolve_path("outputs/train"))

    _, summary = run_data_check(
        images_dir=images_dir,
        masks_dir=masks_dir,
        reports_dir=reports_dir,
        splits_dir=splits_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        strict_size_match=args.strict_size_match,
    )
    if summary["valid_for_training"] == 0:
        raise RuntimeError("No valid training samples found. Please inspect data/reports/data_check_report.csv.")

    train_ids = load_split_ids(splits_dir / "train.txt")
    val_ids = load_split_ids(splits_dir / "val.txt") or train_ids
    if not train_ids:
        raise RuntimeError("The training split is empty. Please check your dataset and split ratios.")

    train_dataset = SegmentationDataset(
        sample_ids=train_ids,
        images_dir=images_dir,
        masks_dir=masks_dir,
        image_size=args.image_size,
        num_classes=args.num_classes,
        augment=True,
    )
    val_dataset = SegmentationDataset(
        sample_ids=val_ids,
        images_dir=images_dir,
        masks_dir=masks_dir,
        image_size=args.image_size,
        num_classes=args.num_classes,
        augment=False,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = get_device(args.device)
    model = build_model(args.model, args.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = args.experiment_name or f"{args.model}_{timestamp}"
    experiment_dir = ensure_dir(models_dir / experiment_name)
    best_checkpoint_path = experiment_dir / "best.pth"
    last_checkpoint_path = experiment_dir / "last.pth"
    history_path = train_output_dir / f"{experiment_name}_history.csv"
    curve_path = train_output_dir / f"{experiment_name}_curve.png"
    summary_path = train_output_dir / f"{experiment_name}_summary.json"

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_iou": [],
        "val_dice": [],
        "val_precision": [],
        "val_recall": [],
        "learning_rate": [],
    }
    best_dice = -1.0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = run_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            device=device,
            num_classes=args.num_classes,
            threshold=args.threshold,
        )
        val_loss, val_metrics = run_epoch(
            model=model,
            data_loader=val_loader,
            optimizer=None,
            device=device,
            num_classes=args.num_classes,
            threshold=args.threshold,
        )
        scheduler.step(val_metrics["dice"])

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_iou"].append(val_metrics["iou"])
        history["val_dice"].append(val_metrics["dice"])
        history["val_precision"].append(val_metrics["precision"])
        history["val_recall"].append(val_metrics["recall"])
        history["learning_rate"].append(optimizer.param_groups[0]["lr"])

        checkpoint = {
            "epoch": epoch,
            "model_name": args.model,
            "num_classes": args.num_classes,
            "image_size": args.image_size,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": val_metrics,
        }
        torch.save(checkpoint, last_checkpoint_path)

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            torch.save(checkpoint, best_checkpoint_path)
            shutil.copy2(best_checkpoint_path, models_dir / f"best_{args.model}.pth")

        print(
            f"[Epoch {epoch:03d}/{args.epochs:03d}] "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} "
            f"{format_metrics(val_metrics)}"
        )

    history_df = pd.DataFrame(history)
    history_df.to_csv(history_path, index=False, encoding="utf-8-sig")
    plot_training_history(history, curve_path)

    training_summary = {
        "experiment_name": experiment_name,
        "best_checkpoint": str(best_checkpoint_path),
        "last_checkpoint": str(last_checkpoint_path),
        "history_csv": str(history_path),
        "curve_png": str(curve_path),
        "best_val_dice": best_dice,
        "epochs": args.epochs,
    }
    save_json(training_summary, summary_path)
    print(f"Training finished. Best checkpoint: {best_checkpoint_path}")


if __name__ == "__main__":
    main()
