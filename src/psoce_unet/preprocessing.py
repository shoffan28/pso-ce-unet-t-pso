"""Preprocessing and PSO-based contrast enhancement (PSO-CE)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import cv2
import numpy as np


@dataclass
class PSOCEConfig:
    """Configuration for PSO-based contrast enhancement."""
    gamma_min: float = 2.0
    gamma_max: float = 8.0
    num_particles: int = 30
    num_iterations: int = 100
    inertia: float = 0.7
    cognitive: float = 1.5
    social: float = 1.5
    seed: int = 42


def normalize_minmax(image: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize an image to [0, 1]."""
    image = image.astype(np.float32)
    min_val = float(np.min(image))
    max_val = float(np.max(image))
    return (image - min_val) / (max_val - min_val + eps)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE to a single-channel image and return values in [0, 1]."""
    img = normalize_minmax(image)
    img_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced = clahe.apply(img_u8)
    return enhanced.astype(np.float32) / 255.0


def power_law_enhance(image: np.ndarray, gamma: float) -> np.ndarray:
    """Apply power-law enhancement to a normalized image."""
    image = np.clip(image.astype(np.float32), 0.0, 1.0)
    return np.power(image, gamma).astype(np.float32)


def _default_fitness(gamma: float, image: np.ndarray) -> float:
    """Fitness used by PSO-CE: maximize intensity standard deviation."""
    enhanced = power_law_enhance(image, gamma)
    return float(np.std(enhanced))


def optimize_gamma_pso(
    image: np.ndarray,
    config: PSOCEConfig | None = None,
    fitness_fn: Callable[[float, np.ndarray], float] = _default_fitness,
) -> tuple[float, dict]:
    """Optimize the power-law gamma parameter using a simple 1-D PSO.

    Returns
    -------
    best_gamma:
        Selected gamma parameter.
    log:
        Dictionary containing the best fitness history.
    """
    config = config or PSOCEConfig()
    rng = np.random.default_rng(config.seed)

    low, high = config.gamma_min, config.gamma_max
    positions = rng.uniform(low, high, size=config.num_particles).astype(np.float32)
    velocities = np.zeros_like(positions)

    personal_best = positions.copy()
    personal_best_scores = np.array([fitness_fn(g, image) for g in positions])
    best_idx = int(np.argmax(personal_best_scores))
    global_best = float(personal_best[best_idx])
    global_best_score = float(personal_best_scores[best_idx])

    history = []
    for iteration in range(config.num_iterations):
        r1 = rng.random(config.num_particles)
        r2 = rng.random(config.num_particles)
        velocities = (
            config.inertia * velocities
            + config.cognitive * r1 * (personal_best - positions)
            + config.social * r2 * (global_best - positions)
        )
        positions = np.clip(positions + velocities, low, high)

        scores = np.array([fitness_fn(float(g), image) for g in positions])
        improved = scores > personal_best_scores
        personal_best[improved] = positions[improved]
        personal_best_scores[improved] = scores[improved]

        best_idx = int(np.argmax(personal_best_scores))
        if float(personal_best_scores[best_idx]) > global_best_score:
            global_best = float(personal_best[best_idx])
            global_best_score = float(personal_best_scores[best_idx])

        history.append(
            {"iteration": iteration + 1, "best_gamma": global_best, "best_fitness": global_best_score}
        )

    return global_best, {"history": history, "best_gamma": global_best, "best_fitness": global_best_score}


def preprocess_image(
    image: np.ndarray,
    image_size: int = 256,
    apply_psoce: bool = True,
    psoce_config: PSOCEConfig | None = None,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid_size: tuple[int, int] = (8, 8),
    output_channels: int = 3,
) -> tuple[np.ndarray, dict]:
    """Resize, normalize, CLAHE-enhance, optionally PSO-CE-enhance, and stack channels."""
    img = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    img = apply_clahe(img, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid_size)

    log = {"psoce_used": bool(apply_psoce)}
    if apply_psoce:
        gamma, pso_log = optimize_gamma_pso(img, config=psoce_config)
        img = power_law_enhance(img, gamma)
        log.update(pso_log)

    img = normalize_minmax(img)
    if output_channels == 1:
        img = img[..., None]
    elif output_channels == 3:
        img = np.repeat(img[..., None], 3, axis=-1)
    else:
        raise ValueError("output_channels must be 1 or 3 for single-modality images.")
    return img.astype(np.float32), log


def preprocess_mask(mask: np.ndarray, image_size: int = 256) -> np.ndarray:
    """Resize and binarize a segmentation mask."""
    mask = cv2.resize(mask, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 0).astype(np.float32)
    return mask[..., None]
