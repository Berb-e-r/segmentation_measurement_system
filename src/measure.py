"""Post-processing and geometric measurement for segmentation masks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage import measure as sk_measure
from skimage.morphology import skeletonize

from src.utils import colorize_mask, ensure_dir, read_image, resolve_path, write_image

MEASUREMENT_COLUMNS = [
    "instance_id",
    "class_id",
    "area",
    "perimeter",
    "bbox_x",
    "bbox_y",
    "bbox_width",
    "bbox_height",
    "major_axis_length",
    "minor_axis_length",
    "aspect_ratio",
    "centroid_x",
    "centroid_y",
    "skeleton_length",
    "contour",
]


def compute_skeleton_length(binary_region: np.ndarray, pixel_scale: float = 1.0) -> float:
    """Approximate centerline length by summing skeleton neighbor connections."""
    if not binary_region.any():
        return 0.0
    skeleton = skeletonize(binary_region > 0)
    length = 0.0
    offsets = [
        (0, 1, 1.0),
        (1, 0, 1.0),
        (1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
    ]
    rows, cols = skeleton.shape
    for y in range(rows):
        for x in range(cols):
            if not skeleton[y, x]:
                continue
            for dy, dx, weight in offsets:
                ny, nx = y + dy, x + dx
                if 0 <= ny < rows and 0 <= nx < cols and skeleton[ny, nx]:
                    length += weight
    return float(length * pixel_scale)


def _axis_endpoints(
    centroid_x: float,
    centroid_y: float,
    orientation: float,
    major_axis_length: float,
    minor_axis_length: float,
) -> dict[str, tuple[int, int]]:
    """Compute drawable endpoints for major and minor axes."""
    dx_major = math.sin(orientation) * major_axis_length / 2.0
    dy_major = math.cos(orientation) * major_axis_length / 2.0
    dx_minor = math.cos(orientation) * minor_axis_length / 2.0
    dy_minor = -math.sin(orientation) * minor_axis_length / 2.0

    major_start = (int(round(centroid_x - dx_major)), int(round(centroid_y - dy_major)))
    major_end = (int(round(centroid_x + dx_major)), int(round(centroid_y + dy_major)))
    minor_start = (int(round(centroid_x - dx_minor)), int(round(centroid_y - dy_minor)))
    minor_end = (int(round(centroid_x + dx_minor)), int(round(centroid_y + dy_minor)))
    return {
        "major_start": major_start,
        "major_end": major_end,
        "minor_start": minor_start,
        "minor_end": minor_end,
    }


def measure_mask(
    mask: np.ndarray,
    num_classes: int = 1,
    min_area: int = 10,
    pixel_scale: float = 1.0,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    """Extract region-level measurement results from a mask."""
    if mask.ndim != 2:
        raise ValueError("measure_mask expects a 2D mask array.")

    mask = mask.astype(np.uint8)
    measurements: list[dict[str, object]] = []
    class_ids = [1] if num_classes == 1 else list(range(1, num_classes))

    for class_id in class_ids:
        labeled_map = sk_measure.label(mask == class_id, connectivity=2)
        for region in sk_measure.regionprops(labeled_map):
            if region.area < min_area:
                continue

            region_mask = labeled_map == region.label
            contours, _ = cv2.findContours(region_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            min_row, min_col, max_row, max_col = region.bbox
            width = float(max_col - min_col)
            height = float(max_row - min_row)
            centroid_y, centroid_x = region.centroid
            aspect_ratio = float(region.major_axis_length / max(region.minor_axis_length, 1e-6))
            axis_points = _axis_endpoints(
                centroid_x=centroid_x,
                centroid_y=centroid_y,
                orientation=float(region.orientation),
                major_axis_length=float(region.major_axis_length),
                minor_axis_length=float(region.minor_axis_length),
            )

            measurement = {
                "instance_id": f"class_{class_id}_region_{region.label}",
                "class_id": int(class_id),
                "area": float(region.area * (pixel_scale**2)),
                "perimeter": float(cv2.arcLength(contour, True) * pixel_scale),
                "bbox_x": int(min_col),
                "bbox_y": int(min_row),
                "bbox_width": float(width * pixel_scale),
                "bbox_height": float(height * pixel_scale),
                "major_axis_length": float(region.major_axis_length * pixel_scale),
                "minor_axis_length": float(region.minor_axis_length * pixel_scale),
                "aspect_ratio": aspect_ratio,
                "centroid_x": float(centroid_x),
                "centroid_y": float(centroid_y),
                "skeleton_length": compute_skeleton_length(region_mask, pixel_scale=pixel_scale),
                "contour": json.dumps(contour.squeeze(1).tolist(), ensure_ascii=False),
                "major_axis_start_x": axis_points["major_start"][0],
                "major_axis_start_y": axis_points["major_start"][1],
                "major_axis_end_x": axis_points["major_end"][0],
                "major_axis_end_y": axis_points["major_end"][1],
                "minor_axis_start_x": axis_points["minor_start"][0],
                "minor_axis_start_y": axis_points["minor_start"][1],
                "minor_axis_end_x": axis_points["minor_end"][0],
                "minor_axis_end_y": axis_points["minor_end"][1],
            }
            measurements.append(measurement)

    dataframe = pd.DataFrame(measurements)
    if not dataframe.empty:
        dataframe = dataframe[
            MEASUREMENT_COLUMNS
            + [
                "major_axis_start_x",
                "major_axis_start_y",
                "major_axis_end_x",
                "major_axis_end_y",
                "minor_axis_start_x",
                "minor_axis_start_y",
                "minor_axis_end_x",
                "minor_axis_end_y",
            ]
        ]
    else:
        dataframe = pd.DataFrame(columns=MEASUREMENT_COLUMNS)
    return measurements, dataframe


def save_measurements(dataframe: pd.DataFrame, save_path: str | Path) -> Path:
    """Save measurement records to CSV."""
    save_path = Path(save_path)
    ensure_dir(save_path.parent)
    dataframe.to_csv(save_path, index=False, encoding="utf-8-sig")
    return save_path


def measure_mask_file(
    mask_path: str | Path,
    output_dir: str | Path,
    num_classes: int = 1,
    min_area: int = 10,
    pixel_scale: float = 1.0,
) -> pd.DataFrame:
    """Measure a single mask file and save CSV output."""
    mask_path = Path(mask_path)
    mask = read_image(mask_path, color=False)
    if num_classes == 1:
        mask = (mask > 0).astype(np.uint8)
    measurements, dataframe = measure_mask(mask, num_classes=num_classes, min_area=min_area, pixel_scale=pixel_scale)
    csv_path = Path(output_dir) / f"{mask_path.stem}_measurements.csv"
    save_measurements(dataframe, csv_path)

    if measurements:
        vis_path = Path(output_dir) / f"{mask_path.stem}_mask_vis.png"
        write_image(vis_path, cv2.cvtColor(colorize_mask(mask, num_classes=num_classes), cv2.COLOR_RGB2BGR))
    return dataframe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure geometric properties from predicted segmentation masks.")
    parser.add_argument("--mask-path", type=str, default="", help="Path to a single mask file.")
    parser.add_argument("--mask-dir", type=str, default="", help="Directory containing predicted masks.")
    parser.add_argument("--output-dir", type=str, default="outputs/measure", help="Directory to save CSV results.")
    parser.add_argument("--num-classes", type=int, default=1, help="1 for binary segmentation, N for multi-class.")
    parser.add_argument("--min-area", type=int, default=10, help="Ignore tiny connected components smaller than this area.")
    parser.add_argument("--pixel-scale", type=float, default=1.0, help="Physical size represented by one pixel.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = resolve_path(args.output_dir)
    ensure_dir(output_dir)

    if args.mask_path:
        dataframe = measure_mask_file(
            mask_path=resolve_path(args.mask_path),
            output_dir=output_dir,
            num_classes=args.num_classes,
            min_area=args.min_area,
            pixel_scale=args.pixel_scale,
        )
        print(dataframe.to_string(index=False) if not dataframe.empty else "No valid target region was measured.")
        return

    mask_dir = resolve_path(args.mask_dir)
    if not mask_dir or not mask_dir.exists():
        raise FileNotFoundError("Please provide --mask-path or a valid --mask-dir.")

    for mask_path in sorted(mask_dir.iterdir()):
        if not mask_path.is_file():
            continue
        if mask_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
            continue
        dataframe = measure_mask_file(
            mask_path=mask_path,
            output_dir=output_dir,
            num_classes=args.num_classes,
            min_area=args.min_area,
            pixel_scale=args.pixel_scale,
        )
        print(f"[Measured] {mask_path.name}: {len(dataframe)} region(s)")


if __name__ == "__main__":
    main()
