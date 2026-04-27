"""Inference pipeline for single image, folder batch, and app integration."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch

from src.measure import measure_mask, save_measurements
from src.model_factory import build_model
from src.visualize import save_visualization_assets
from src.utils import (
    colorize_mask,
    ensure_dir,
    get_device,
    list_images,
    read_image,
    resolve_path,
    write_image,
)


def preprocess_image(image_rgb: np.ndarray, image_size: int) -> torch.Tensor:
    """Resize and convert an image to a normalized tensor."""
    resized = cv2.resize(image_rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    return tensor


def heuristic_segment(image_rgb: np.ndarray) -> np.ndarray:
    """Fallback segmentation based on classic image processing for smoke tests."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    return (closed > 0).astype(np.uint8)


def load_model_and_metadata(
    weights_path: str | Path | None,
    model_name: str,
    num_classes: int,
    image_size: int,
    device: torch.device,
) -> tuple[torch.nn.Module | None, dict[str, Any]]:
    """Load a trained model checkpoint when available."""
    metadata = {
        "model_name": model_name,
        "num_classes": num_classes,
        "image_size": image_size,
        "weights_loaded": False,
        "note": "",
    }
    if not weights_path:
        metadata["note"] = "No checkpoint provided. Using heuristic segmentation fallback."
        return None, metadata

    weights_path = Path(weights_path)
    if not weights_path.exists():
        metadata["note"] = f"Checkpoint not found at {weights_path}. Using heuristic segmentation fallback."
        return None, metadata

    checkpoint = torch.load(weights_path, map_location=device)
    metadata.update(
        {
            "model_name": checkpoint.get("model_name", model_name),
            "num_classes": checkpoint.get("num_classes", num_classes),
            "image_size": checkpoint.get("image_size", image_size),
            "weights_loaded": True,
            "note": f"Loaded checkpoint: {weights_path}",
        }
    )
    model = build_model(metadata["model_name"], metadata["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, metadata


@torch.inference_mode()
def predict_mask(
    image_rgb: np.ndarray,
    model: torch.nn.Module | None,
    metadata: dict[str, Any],
    device: torch.device,
    threshold: float = 0.5,
) -> np.ndarray:
    """Predict a mask using the checkpointed model or the heuristic fallback."""
    if model is None:
        return heuristic_segment(image_rgb)

    image_size = int(metadata["image_size"])
    num_classes = int(metadata["num_classes"])
    original_h, original_w = image_rgb.shape[:2]
    tensor = preprocess_image(image_rgb, image_size).to(device)
    logits = model(tensor)
    if logits.shape[1] == 1:
        probs = torch.sigmoid(logits)
        prediction = (probs > threshold).long().squeeze().cpu().numpy().astype(np.uint8)
    else:
        prediction = torch.argmax(logits, dim=1).squeeze().cpu().numpy().astype(np.uint8)
    prediction = cv2.resize(prediction, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
    if num_classes == 1:
        prediction = (prediction > 0).astype(np.uint8)
    return prediction


def run_inference_on_array(
    image_rgb: np.ndarray,
    sample_id: str,
    weights_path: str | Path | None = None,
    model_name: str = "unet",
    num_classes: int = 1,
    image_size: int = 512,
    threshold: float = 0.5,
    device: str = "auto",
    output_root: str | Path = "outputs",
    min_area: int = 10,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Full inference pipeline: segmentation, measurement, visualization, and export."""
    output_root = Path(output_root)
    infer_dir = ensure_dir(output_root / "infer")
    vis_dir = ensure_dir(output_root / "vis")
    measure_dir = ensure_dir(output_root / "measure")

    torch_device = get_device(device)
    model, metadata = load_model_and_metadata(weights_path, model_name, num_classes, image_size, torch_device)
    predicted_mask = predict_mask(image_rgb=image_rgb, model=model, metadata=metadata, device=torch_device, threshold=threshold)

    actual_num_classes = int(metadata["num_classes"])
    measurements, dataframe = measure_mask(predicted_mask, num_classes=actual_num_classes, min_area=min_area)
    visualization_paths = save_visualization_assets(
        image_rgb=image_rgb,
        mask=predicted_mask,
        measurements=measurements,
        output_dir=vis_dir,
        sample_id=sample_id,
        num_classes=actual_num_classes,
    )
    mask_rgb = colorize_mask(predicted_mask, num_classes=actual_num_classes)

    if save_outputs:
        write_image(infer_dir / f"{sample_id}_mask.png", cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR))
        save_measurements(dataframe, measure_dir / f"{sample_id}_measurements.csv")

    result = {
        "sample_id": sample_id,
        "image_rgb": image_rgb,
        "mask": predicted_mask,
        "mask_rgb": mask_rgb,
        "overlay_rgb": cv2.cvtColor(read_image(visualization_paths["overlay_path"], color=True), cv2.COLOR_BGR2RGB),
        "summary_rgb": cv2.cvtColor(read_image(visualization_paths["summary_path"], color=True), cv2.COLOR_BGR2RGB),
        "measurements": measurements,
        "dataframe": dataframe,
        "metadata": metadata,
        "saved_paths": visualization_paths,
    }
    return result


def run_inference_on_path(
    image_path: str | Path,
    weights_path: str | Path | None = None,
    model_name: str = "unet",
    num_classes: int = 1,
    image_size: int = 512,
    threshold: float = 0.5,
    device: str = "auto",
    output_root: str | Path = "outputs",
    min_area: int = 10,
) -> dict[str, Any]:
    """Run inference for an image file path."""
    image_path = Path(image_path)
    image_bgr = read_image(image_path, color=True)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return run_inference_on_array(
        image_rgb=image_rgb,
        sample_id=image_path.stem,
        weights_path=weights_path,
        model_name=model_name,
        num_classes=num_classes,
        image_size=image_size,
        threshold=threshold,
        device=device,
        output_root=output_root,
        min_area=min_area,
        save_outputs=True,
    )


def batch_inference(
    input_dir: str | Path,
    weights_path: str | Path | None,
    model_name: str,
    num_classes: int,
    image_size: int,
    threshold: float,
    device: str,
    output_root: str | Path,
    min_area: int,
) -> pd.DataFrame:
    """Run folder-level inference and merge all measurements."""
    rows: list[pd.DataFrame] = []
    for image_path in list_images(input_dir):
        result = run_inference_on_path(
            image_path=image_path,
            weights_path=weights_path,
            model_name=model_name,
            num_classes=num_classes,
            image_size=image_size,
            threshold=threshold,
            device=device,
            output_root=output_root,
            min_area=min_area,
        )
        dataframe = result["dataframe"].copy()
        if not dataframe.empty:
            dataframe.insert(0, "sample_id", image_path.stem)
            rows.append(dataframe)
        print(f"[Infer] {image_path.name} -> {len(dataframe)} region(s)")

    merged = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not merged.empty:
        merged.to_csv(Path(output_root) / "measure" / "batch_measurements.csv", index=False, encoding="utf-8-sig")
    return merged


def default_weights_path() -> Path:
    """Return a friendly default checkpoint path for CLI and app use."""
    return Path(__file__).resolve().parents[1] / "models" / "best_unet.pth"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run segmentation inference and post-measurement.")
    parser.add_argument("--input", type=str, default="", help="Path to one image file.")
    parser.add_argument("--input-dir", type=str, default="", help="Path to a directory of images.")
    parser.add_argument("--weights", type=str, default=str(default_weights_path()), help="Path to trained model weights.")
    parser.add_argument("--model", type=str, default="unet", choices=["unet", "deeplabv3", "deeplabv3plus"], help="Model name.")
    parser.add_argument("--num-classes", type=int, default=1, help="1 for binary segmentation, N for multi-class.")
    parser.add_argument("--image-size", type=int, default=512, help="Inference resize size.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold used for binary segmentation.")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, or cuda:0.")
    parser.add_argument("--output-root", type=str, default="outputs", help="Root folder to save inference outputs.")
    parser.add_argument("--min-area", type=int, default=10, help="Ignore measured regions smaller than this area.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = resolve_path(args.output_root)
    ensure_dir(output_root)

    weights_path = resolve_path(args.weights) if args.weights else None
    if args.input:
        result = run_inference_on_path(
            image_path=resolve_path(args.input),
            weights_path=weights_path,
            model_name=args.model,
            num_classes=args.num_classes,
            image_size=args.image_size,
            threshold=args.threshold,
            device=args.device,
            output_root=output_root,
            min_area=args.min_area,
        )
        dataframe = result["dataframe"]
        print(result["metadata"]["note"])
        print(dataframe.to_string(index=False) if not dataframe.empty else "No valid target region was detected.")
        return

    if args.input_dir:
        merged = batch_inference(
            input_dir=resolve_path(args.input_dir),
            weights_path=weights_path,
            model_name=args.model,
            num_classes=args.num_classes,
            image_size=args.image_size,
            threshold=args.threshold,
            device=args.device,
            output_root=output_root,
            min_area=args.min_area,
        )
        print(f"Batch inference finished. Total measured regions: {len(merged)}")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raise FileNotFoundError(f"Please provide --input or --input-dir. Example run stamp: {timestamp}")


if __name__ == "__main__":
    main()
