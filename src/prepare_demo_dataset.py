"""Generate a small synthetic dataset so the project can run end to end quickly."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.data_check import run_data_check
from src.utils import ensure_dir, write_image


def random_background(image_size: int, rng: np.random.Generator) -> np.ndarray:
    """Create a textured background."""
    base = rng.normal(loc=180, scale=30, size=(image_size, image_size, 3)).clip(0, 255).astype(np.uint8)
    gradient = np.linspace(0, 40, image_size, dtype=np.uint8)
    base[:, :, 0] = np.clip(base[:, :, 0] + gradient[None, :], 0, 255)
    base[:, :, 1] = np.clip(base[:, :, 1] + gradient[:, None], 0, 255)
    return cv2.GaussianBlur(base, (5, 5), 0)


def random_polyline(image_size: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a thin elongated target polyline."""
    num_points = int(rng.integers(4, 8))
    points = []
    x = int(rng.integers(30, image_size - 30))
    y = int(rng.integers(30, image_size - 30))
    points.append([x, y])
    for _ in range(num_points - 1):
        x = int(np.clip(x + rng.integers(-70, 70), 20, image_size - 20))
        y = int(np.clip(y + rng.integers(-70, 70), 20, image_size - 20))
        points.append([x, y])
    return np.array(points, dtype=np.int32)


def generate_sample(image_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate one synthetic image-mask pair."""
    image = random_background(image_size, rng)
    mask = np.zeros((image_size, image_size), dtype=np.uint8)

    object_count = int(rng.integers(1, 4))
    for _ in range(object_count):
        points = random_polyline(image_size, rng)
        thickness = int(rng.integers(8, 20))
        cv2.polylines(mask, [points], isClosed=False, color=255, thickness=thickness)
        if rng.random() > 0.5:
            center = tuple(points[len(points) // 2])
            axes = (int(rng.integers(15, 40)), int(rng.integers(4, 12)))
            angle = float(rng.integers(0, 180))
            cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1)

    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    mask = (mask > 64).astype(np.uint8) * 255

    target_color = np.array(
        [
            int(rng.integers(20, 70)),
            int(rng.integers(110, 180)),
            int(rng.integers(180, 255)),
        ],
        dtype=np.uint8,
    )
    image[mask > 0] = (0.35 * image[mask > 0] + 0.65 * target_color).astype(np.uint8)

    noise = rng.normal(0, 7, size=image.shape).astype(np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return image, mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a synthetic demo dataset for segmentation.")
    parser.add_argument("--count", type=int, default=120, help="Number of samples to generate.")
    parser.add_argument("--image-size", type=int, default=512, help="Image size.")
    parser.add_argument("--output-root", type=str, default="data", help="Root data directory.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    output_root = Path(args.output_root)
    images_dir = ensure_dir(output_root / "images")
    masks_dir = ensure_dir(output_root / "masks")
    reports_dir = ensure_dir(output_root / "reports")
    splits_dir = ensure_dir(output_root / "splits")

    for index in range(args.count):
        image, mask = generate_sample(args.image_size, rng)
        sample_id = f"sample_{index:04d}"
        write_image(images_dir / f"{sample_id}.png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        write_image(masks_dir / f"{sample_id}.png", mask)

    _, summary = run_data_check(
        images_dir=images_dir,
        masks_dir=masks_dir,
        reports_dir=reports_dir,
        splits_dir=splits_dir,
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1,
        seed=args.seed,
        strict_size_match=False,
    )
    print(f"Synthetic dataset generated at: {output_root.resolve()}")
    print(summary)


if __name__ == "__main__":
    main()
