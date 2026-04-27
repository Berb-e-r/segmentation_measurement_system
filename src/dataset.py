"""Dataset helpers for image and mask loading."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils import build_stem_index, read_image


class SegmentationDataset(Dataset):
    """Torch dataset for paired image and mask segmentation data."""

    def __init__(
        self,
        sample_ids: list[str],
        images_dir: str | Path,
        masks_dir: str | Path | None = None,
        image_size: int = 512,
        num_classes: int = 1,
        augment: bool = False,
    ) -> None:
        self.sample_ids = sample_ids
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir) if masks_dir else None
        self.image_size = image_size
        self.num_classes = num_classes
        self.augment = augment
        self.image_index, _ = build_stem_index(self.images_dir)
        self.mask_index, _ = build_stem_index(self.masks_dir) if self.masks_dir else ({}, {})

    def __len__(self) -> int:
        return len(self.sample_ids)

    def _resize(self, image: np.ndarray, is_mask: bool) -> np.ndarray:
        interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
        return cv2.resize(image, (self.image_size, self.image_size), interpolation=interpolation)

    def _apply_augment(self, image: np.ndarray, mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
        if random.random() > 0.5:
            image = np.ascontiguousarray(np.fliplr(image))
            if mask is not None:
                mask = np.ascontiguousarray(np.fliplr(mask))
        if random.random() > 0.5:
            image = np.ascontiguousarray(np.flipud(image))
            if mask is not None:
                mask = np.ascontiguousarray(np.flipud(mask))
        return image, mask

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | tuple[int, int]]:
        sample_id = self.sample_ids[index]
        image_path = self.image_index[sample_id]
        image_bgr = read_image(image_path, color=True)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        original_size = image_rgb.shape[:2]

        mask: np.ndarray | None = None
        if self.masks_dir is not None:
            mask_path = self.mask_index[sample_id]
            mask = read_image(mask_path, color=False)
            if self.num_classes == 1:
                mask = (mask > 0).astype(np.uint8)
            else:
                mask = np.clip(mask.astype(np.int64), 0, self.num_classes - 1).astype(np.uint8)

        image_rgb = self._resize(image_rgb, is_mask=False)
        if mask is not None:
            mask = self._resize(mask, is_mask=True)

        if self.augment:
            image_rgb, mask = self._apply_augment(image_rgb, mask)

        image_tensor = torch.from_numpy(image_rgb.transpose(2, 0, 1)).float() / 255.0
        sample: dict[str, torch.Tensor | str | tuple[int, int]] = {
            "image": image_tensor,
            "sample_id": sample_id,
            "original_size": original_size,
        }
        if mask is not None:
            sample["mask"] = torch.from_numpy(mask).long()
        return sample


def load_split_ids(split_path: str | Path) -> list[str]:
    """Load split identifiers from a txt file."""
    split_path = Path(split_path)
    if not split_path.exists():
        return []
    with split_path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def save_split_ids(sample_ids: list[str], split_path: str | Path) -> None:
    """Persist split ids to a text file."""
    split_path = Path(split_path)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with split_path.open("w", encoding="utf-8") as handle:
        for sample_id in sample_ids:
            handle.write(f"{sample_id}\n")
