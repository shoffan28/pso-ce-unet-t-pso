"""Visualization utilities for segmentation predictions and TP/FP/FN overlays."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .evaluate import load_model
from .metrics import evaluate_prediction
from .train import load_experiment_data
from .utils import ensure_dir, load_config


def make_error_overlay(image: np.ndarray, gt: np.ndarray, pred: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Create RGB TP/FP/FN overlay on a grayscale or RGB MRI image.

    Color coding:
    - TP: yellow-green
    - FP: red
    - FN: cyan
    """
    img = np.squeeze(image)
    if img.ndim == 3:
        base = img[..., :3]
        if base.shape[-1] == 1:
            base = np.repeat(base, 3, axis=-1)
    else:
        base = np.repeat(img[..., None], 3, axis=-1)
    base = base.astype(np.float32)
    base = (base - base.min()) / (base.max() - base.min() + 1e-8)

    gt = (np.squeeze(gt) > 0.5)
    pred = (np.squeeze(pred) > 0.5)
    tp = gt & pred
    fp = ~gt & pred
    fn = gt & ~pred

    overlay = base.copy()
    colors = {
        "tp": np.array([0.70, 1.00, 0.10], dtype=np.float32),
        "fp": np.array([1.00, 0.05, 0.05], dtype=np.float32),
        "fn": np.array([0.00, 0.90, 1.00], dtype=np.float32),
    }
    for mask, color in [(tp, colors["tp"]), (fp, colors["fp"]), (fn, colors["fn"] )]:
        overlay[mask] = (1.0 - alpha) * overlay[mask] + alpha * color
    return np.clip(overlay, 0, 1)


def plot_case(image: np.ndarray, gt: np.ndarray, prob: np.ndarray, out_path: str | Path, title: str | None = None):
    pred = (prob > 0.5).astype(np.uint8)
    metrics = evaluate_prediction(gt, prob)
    overlay = make_error_overlay(image, gt, pred)

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    axes[0].imshow(np.squeeze(image[..., 0] if image.ndim == 3 else image), cmap="gray")
    axes[0].set_title("MRI")
    axes[1].imshow(np.squeeze(gt), cmap="viridis")
    axes[1].set_title("Ground Truth")
    axes[2].imshow(np.squeeze(pred), cmap="viridis")
    axes[2].set_title("Prediction")
    axes[3].imshow(overlay)
    axes[3].set_title("Error Overlay")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title or f"DSC={metrics['DSC']:.4f}, JI={metrics['JI']:.4f}")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return metrics


def run(config_path: str, weights_path: str, num_samples: int = 6):
    cfg = load_config(config_path)
    output_dir = ensure_dir(Path(cfg.get("output_dir", "outputs/experiment")) / "figures")
    data_splits = load_experiment_data(cfg)
    test_images, test_masks, _ = data_splits["test"]
    model = load_model(weights_path)

    for idx in range(min(num_samples, len(test_images))):
        image = test_images[idx]
        gt = test_masks[idx]
        prob = model.predict(image[None, ...], verbose=0)[0]
        plot_case(image, gt, prob, output_dir / f"case_{idx:03d}.png")


def main():
    parser = argparse.ArgumentParser(description="Generate prediction and error-overlay figures.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--num-samples", type=int, default=6)
    args = parser.parse_args()
    run(args.config, args.weights, num_samples=args.num_samples)


if __name__ == "__main__":
    main()
