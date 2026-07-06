"""Dataset loading utilities for Figshare/FBTS and BraTS 2021 slice data."""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from .preprocessing import PSOCEConfig, preprocess_image, preprocess_mask


def _read_gray(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def list_figshare_pairs(root: str | Path, tumor_class: str | None = None) -> list[tuple[str, str, str]]:
    """Return (image_path, mask_path, class_name) pairs from a Figshare-style folder."""
    root = Path(root)
    classes = [tumor_class] if tumor_class else ["Meningioma", "Glioma", "Pituitary"]
    pairs: list[tuple[str, str, str]] = []
    for cls_name in classes:
        image_dir = root / "images" / cls_name
        mask_dir = root / "masks" / cls_name
        image_paths = sorted(image_dir.glob("*.png"))
        for img_path in image_paths:
            mask_path = mask_dir / img_path.name
            if not mask_path.exists():
                raise FileNotFoundError(f"Missing mask for {img_path}: {mask_path}")
            pairs.append((str(img_path), str(mask_path), cls_name))
    return pairs


def load_figshare_arrays(
    root: str | Path,
    tumor_class: str | None = None,
    image_size: int = 256,
    apply_psoce: bool = True,
    psoce_config: PSOCEConfig | None = None,
    output_channels: int = 3,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load Figshare/FBTS images and masks into NumPy arrays."""
    pairs = list_figshare_pairs(root, tumor_class=tumor_class)
    images, masks, rows = [], [], []
    for image_path, mask_path, cls_name in tqdm(pairs, desc="Loading Figshare"):
        img_raw = _read_gray(image_path)
        mask_raw = _read_gray(mask_path)
        img, log = preprocess_image(
            img_raw,
            image_size=image_size,
            apply_psoce=apply_psoce,
            psoce_config=psoce_config,
            output_channels=output_channels,
        )
        mask = preprocess_mask(mask_raw, image_size=image_size)
        images.append(img)
        masks.append(mask)
        rows.append(
            {
                "image_path": image_path,
                "mask_path": mask_path,
                "class": cls_name,
                "case_id": Path(image_path).stem,
                "best_gamma": log.get("best_gamma"),
            }
        )
    return np.asarray(images, dtype=np.float32), np.asarray(masks, dtype=np.float32), pd.DataFrame(rows)


def _brats_modality_filename(modality: str) -> str:
    mapping = {"FLAIR": "FLAIR.png", "T1": "T1.png", "T1CE": "T1CE.png", "T1-CE": "T1CE.png", "T2": "T2.png"}
    if modality not in mapping:
        raise ValueError(f"Unsupported modality: {modality}")
    return mapping[modality]


def _brats_mask_filename(modality: str) -> str:
    mapping = {
        "FLAIR": "FLAIR_masked.png",
        "T1": "T1_masked.png",
        "T1CE": "T1CE_masked.png",
        "T1-CE": "T1CE_masked.png",
        "T2": "T2_masked.png",
    }
    if modality not in mapping:
        raise ValueError(f"Unsupported modality: {modality}")
    return mapping[modality]


def load_brats2021_arrays(
    images_slice_path: str | Path,
    images_mask_path: str | Path,
    modalities: Sequence[str] = ("FLAIR",),
    image_size: int = 256,
    apply_psoce: bool = True,
    psoce_config: PSOCEConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load BraTS 2021 slice folders as single-modality or stacked multimodal arrays.

    If more than one modality is provided, modalities are stacked as channels.
    A single binary Whole Tumor mask is loaded using the first modality's mask filename.
    """
    images_slice_path = Path(images_slice_path)
    images_mask_path = Path(images_mask_path)
    subject_dirs = sorted([p for p in images_slice_path.glob("*/") if p.is_dir()])

    images, masks, rows = [], [], []
    for subject_dir in tqdm(subject_dirs, desc="Loading BraTS 2021"):
        subject_id = subject_dir.name
        channel_images = []
        gamma_values = {}
        for modality in modalities:
            img_path = subject_dir / _brats_modality_filename(modality)
            img_raw = _read_gray(img_path)
            img, log = preprocess_image(
                img_raw,
                image_size=image_size,
                apply_psoce=apply_psoce,
                psoce_config=psoce_config,
                output_channels=1,
            )
            channel_images.append(img[..., 0])
            gamma_values[modality] = log.get("best_gamma")

        stacked = np.stack(channel_images, axis=-1).astype(np.float32)
        mask_path = images_mask_path / subject_id / _brats_mask_filename(modalities[0])
        mask_raw = _read_gray(mask_path)
        mask = preprocess_mask(mask_raw, image_size=image_size)
        images.append(stacked)
        masks.append(mask)
        rows.append(
            {
                "subject_id": subject_id,
                "mask_path": str(mask_path),
                "modalities": ",".join(modalities),
                "best_gamma": gamma_values,
            }
        )
    return np.asarray(images, dtype=np.float32), np.asarray(masks, dtype=np.float32), pd.DataFrame(rows)


def split_arrays(
    images: np.ndarray,
    masks: np.ndarray,
    metadata: pd.DataFrame,
    train_size: float = 0.8,
    val_size: float = 0.1,
    test_size: float = 0.1,
    seed: int = 42,
) -> dict:
    """Split arrays into train/validation/test partitions.

    For leakage-aware experiments, provide a precomputed split manifest instead of
    relying on this simple random split.
    """
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("train_size + val_size + test_size must equal 1.0")

    idx = np.arange(len(images))
    train_idx, temp_idx = train_test_split(idx, train_size=train_size, random_state=seed, shuffle=True)
    val_fraction = val_size / (val_size + test_size)
    val_idx, test_idx = train_test_split(temp_idx, train_size=val_fraction, random_state=seed, shuffle=True)

    def pack(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        return images[indices], masks[indices], metadata.iloc[indices].reset_index(drop=True)

    return {"train": pack(train_idx), "val": pack(val_idx), "test": pack(test_idx)}


def make_tf_dataset(
    images: np.ndarray,
    masks: np.ndarray,
    batch_size: int = 8,
    shuffle: bool = True,
    seed: int = 42,
) -> tf.data.Dataset:
    """Create a TensorFlow dataset from arrays."""
    ds = tf.data.Dataset.from_tensor_slices((images.astype(np.float32), masks.astype(np.float32)))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(images), 2048), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
