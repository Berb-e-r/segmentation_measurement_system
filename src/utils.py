"""Utility helpers shared across the project."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# A compact but clear color palette for mask visualization.
DEFAULT_COLORS = np.array(
    [
        [0, 0, 0],
        [255, 99, 71],
        [0, 176, 240],
        [255, 192, 0],
        [112, 173, 71],
        [146, 39, 143],
        [0, 112, 192],
        [255, 0, 102],
    ],
    dtype=np.uint8,
)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not exist."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_path(path_like: str | Path | None) -> Path | None:
    """Resolve a path relative to the project root."""
    if path_like in (None, ""):
        return None
    path = Path(path_like)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device: str = "auto") -> torch.device:
    """Return the preferred torch device."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_yaml(path: str | Path | None) -> dict[str, Any]:
    """Load a YAML file. Returns an empty dict when the file is missing."""
    resolved = resolve_path(path)
    if not resolved or not resolved.exists():
        return {}
    with resolved.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def save_json(data: Any, path: str | Path) -> None:
    """Persist a JSON file with UTF-8 encoding."""
    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def list_images(directory: str | Path) -> list[Path]:
    """List supported image files from a directory."""
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(
        [path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
    )


def build_stem_index(directory: str | Path) -> tuple[dict[str, Path], dict[str, list[Path]]]:
    """Index images by file stem and collect duplicates."""
    index: dict[str, Path] = {}
    duplicates: dict[str, list[Path]] = {}
    for path in list_images(directory):
        if path.stem in index:
            duplicates.setdefault(path.stem, [index[path.stem]]).append(path)
            continue
        index[path.stem] = path
    return index, duplicates


def find_image_by_stem(directory: str | Path, stem: str) -> Path:
    """Find an image file by stem."""
    index, _ = build_stem_index(directory)
    if stem not in index:
        raise FileNotFoundError(f"Could not find an image named '{stem}' under: {directory}")
    return index[stem]


def read_image(path: str | Path, color: bool = True) -> np.ndarray:
    """Read an image with unicode path support on Windows."""
    path = Path(path)
    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    file_bytes = np.fromfile(path, dtype=np.uint8)
    if file_bytes.size == 0:
        raise ValueError(f"Failed to read image bytes from: {path}")
    image = cv2.imdecode(file_bytes, flag)
    if image is None:
        raise ValueError(f"Failed to decode image: {path}")
    return image


def write_image(path: str | Path, image: np.ndarray) -> None:
    """Write an image with unicode path support on Windows."""
    path = Path(path)
    ensure_dir(path.parent)
    suffix = path.suffix or ".png"
    success, encoded = cv2.imencode(suffix, image)
    if not success:
        raise ValueError(f"Failed to encode image for writing: {path}")
    encoded.tofile(str(path))


def extract_logits(model_output: Any) -> torch.Tensor:
    """Handle torchvision segmentation outputs and plain tensors uniformly."""
    if isinstance(model_output, dict):
        return model_output["out"]
    return model_output


def mask_from_logits(logits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Convert raw model logits to discrete mask labels."""
    if logits.shape[1] == 1:
        probs = torch.sigmoid(logits)
        return (probs > threshold).long().squeeze(1)
    return torch.argmax(logits, dim=1)


def colorize_mask(mask: np.ndarray, num_classes: int = 1, colors: np.ndarray | None = None) -> np.ndarray:
    """Convert a mask to an RGB visualization."""
    mask = mask.astype(np.int32)
    palette = colors if colors is not None else DEFAULT_COLORS
    if num_classes <= 1:
        rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
        rgb[mask > 0] = palette[1]
        return rgb

    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    max_label = int(mask.max()) if mask.size else 0
    for label in range(0, max_label + 1):
        color = palette[label % len(palette)]
        rgb[mask == label] = color
    return rgb


def overlay_mask(image_rgb: np.ndarray, mask_rgb: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a color mask with an RGB image."""
    blended = image_rgb.astype(np.float32) * (1.0 - alpha) + mask_rgb.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def compute_confusion_matrix(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Accumulate a confusion matrix for segmentation."""
    total_classes = 2 if num_classes == 1 else num_classes
    pred_flat = pred_mask.astype(np.int64).reshape(-1)
    gt_flat = gt_mask.astype(np.int64).reshape(-1)
    valid = (gt_flat >= 0) & (gt_flat < total_classes)
    indices = total_classes * gt_flat[valid] + pred_flat[valid]
    confusion = np.bincount(indices, minlength=total_classes**2).reshape(total_classes, total_classes)
    return confusion


def compute_metrics_from_confusion(confusion: np.ndarray, num_classes: int) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Compute IoU, Dice, Precision, and Recall from a confusion matrix."""
    total_classes = confusion.shape[0]
    eval_class_ids = [1] if num_classes == 1 else list(range(1, total_classes))
    if not eval_class_ids:
        eval_class_ids = list(range(total_classes))

    per_class: list[dict[str, float]] = []
    for class_id in eval_class_ids:
        tp = float(confusion[class_id, class_id])
        fp = float(confusion[:, class_id].sum() - tp)
        fn = float(confusion[class_id, :].sum() - tp)
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        iou = tp / (tp + fp + fn + 1e-8)
        dice = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-8)
        per_class.append(
            {
                "class_id": class_id,
                "precision": precision,
                "recall": recall,
                "iou": iou,
                "dice": dice,
            }
        )

    summary = {
        "precision": float(np.mean([item["precision"] for item in per_class])),
        "recall": float(np.mean([item["recall"] for item in per_class])),
        "iou": float(np.mean([item["iou"] for item in per_class])),
        "miou": float(np.mean([item["iou"] for item in per_class])),
        "dice": float(np.mean([item["dice"] for item in per_class])),
    }
    return summary, per_class


def plot_training_history(history: dict[str, list[float]], save_path: str | Path) -> None:
    """Save training curves to disk."""
    save_path = Path(save_path)
    ensure_dir(save_path.parent)

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="train_loss", marker="o")
    axes[0].plot(epochs, history["val_loss"], label="val_loss", marker="o")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.3)

    axes[1].plot(epochs, history["val_iou"], label="val_iou", marker="o")
    axes[1].plot(epochs, history["val_dice"], label="val_dice", marker="o")
    axes[1].set_title("Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def as_serializable_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Convert numpy and torch scalar values to JSON-safe Python objects."""
    converted: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, (np.floating, np.integer)):
            converted[key] = value.item()
        elif torch.is_tensor(value):
            converted[key] = value.item()
        else:
            converted[key] = value
    return converted


def format_metrics(metrics: dict[str, float]) -> str:
    """Format segmentation metrics for console output."""
    ordered_keys = ["iou", "miou", "dice", "precision", "recall"]
    return " | ".join(f"{key}={metrics[key]:.4f}" for key in ordered_keys if key in metrics)


def flatten_columns(dataframe_columns: Iterable[str]) -> list[str]:
    """Keep dataframe column ordering stable after optional filtering."""
    return [column for column in dataframe_columns]
