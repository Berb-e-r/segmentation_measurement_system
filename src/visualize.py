"""Visualization utilities for masks, contours, and measurement overlays."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.utils import colorize_mask, ensure_dir, overlay_mask, write_image


def draw_measurement_overlay(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    measurements: list[dict[str, object]],
    num_classes: int = 1,
) -> np.ndarray:
    """Draw contours, bounding boxes, axis lines, and text labels on an image."""
    mask_rgb = colorize_mask(mask, num_classes=num_classes)
    overlay_bgr = cv2.cvtColor(overlay_mask(image_rgb, mask_rgb, alpha=0.35), cv2.COLOR_RGB2BGR)

    for item in measurements:
        contour_points = np.array(json.loads(str(item["contour"])), dtype=np.int32).reshape(-1, 1, 2)
        cv2.drawContours(overlay_bgr, [contour_points], contourIdx=-1, color=(60, 220, 20), thickness=2)

        x = int(item["bbox_x"])
        y = int(item["bbox_y"])
        w = int(round(float(item["bbox_width"])))
        h = int(round(float(item["bbox_height"])))
        cv2.rectangle(overlay_bgr, (x, y), (x + w, y + h), color=(255, 255, 0), thickness=2)

        major_start = (int(item["major_axis_start_x"]), int(item["major_axis_start_y"]))
        major_end = (int(item["major_axis_end_x"]), int(item["major_axis_end_y"]))
        cv2.line(overlay_bgr, major_start, major_end, color=(0, 0, 255), thickness=2)

        minor_start = (int(item["minor_axis_start_x"]), int(item["minor_axis_start_y"]))
        minor_end = (int(item["minor_axis_end_x"]), int(item["minor_axis_end_y"]))
        cv2.line(overlay_bgr, minor_start, minor_end, color=(255, 0, 0), thickness=2)

        centroid = (int(round(float(item["centroid_x"]))), int(round(float(item["centroid_y"]))))
        cv2.circle(overlay_bgr, centroid, radius=4, color=(255, 255, 255), thickness=-1)

        text = (
            f"id={item['class_id']} "
            f"area={float(item['area']):.1f} "
            f"len={float(item['major_axis_length']):.1f}"
        )
        text_origin = (x, max(20, y - 8))
        cv2.putText(
            overlay_bgr,
            text,
            text_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)


def build_summary_panel(image_rgb: np.ndarray, mask_rgb: np.ndarray, overlay_rgb: np.ndarray) -> np.ndarray:
    """Concatenate original image, mask, and overlay into one summary panel."""
    images = [image_rgb, mask_rgb, overlay_rgb]
    labels = ["Original", "Mask", "Overlay"]
    canvas_items: list[np.ndarray] = []
    for label, image in zip(labels, images, strict=True):
        panel = image.copy()
        if panel.ndim == 2:
            panel = cv2.cvtColor(panel, cv2.COLOR_GRAY2RGB)
        cv2.putText(
            panel,
            label,
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        canvas_items.append(panel)
    return np.concatenate(canvas_items, axis=1)


def save_visualization_assets(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    measurements: list[dict[str, object]],
    output_dir: str | Path,
    sample_id: str,
    num_classes: int = 1,
) -> dict[str, Path]:
    """Save mask, overlay, and summary-panel visualizations."""
    output_dir = Path(output_dir)
    ensure_dir(output_dir)
    mask_rgb = colorize_mask(mask, num_classes=num_classes)
    overlay_rgb = draw_measurement_overlay(image_rgb, mask, measurements, num_classes=num_classes)
    summary_rgb = build_summary_panel(image_rgb, mask_rgb, overlay_rgb)

    mask_path = output_dir / f"{sample_id}_mask.png"
    overlay_path = output_dir / f"{sample_id}_overlay.png"
    summary_path = output_dir / f"{sample_id}_summary.png"

    write_image(mask_path, cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR))
    write_image(overlay_path, cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
    write_image(summary_path, cv2.cvtColor(summary_rgb, cv2.COLOR_RGB2BGR))
    return {"mask_path": mask_path, "overlay_path": overlay_path, "summary_path": summary_path}
