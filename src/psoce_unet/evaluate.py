"""Evaluate a trained U-Net model on the held-out test partition."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import tensorflow as tf
from tqdm import tqdm

from .data import make_tf_dataset
from .metrics import dice_coef_tf, dice_loss, evaluate_prediction, jaccard_index_tf
from .train import load_experiment_data
from .utils import ensure_dir, load_config


def load_model(weights_path: str | Path) -> tf.keras.Model:
    return tf.keras.models.load_model(
        str(weights_path),
        custom_objects={
            "dice_loss": dice_loss,
            "dice_coef_tf": dice_coef_tf,
            "jaccard_index_tf": jaccard_index_tf,
        },
    )


def run(config_path: str, weights_path: str):
    cfg = load_config(config_path)
    output_dir = ensure_dir(cfg.get("output_dir", "outputs/experiment"))
    data_splits = load_experiment_data(cfg)
    test_images, test_masks, test_meta = data_splits["test"]

    model = load_model(weights_path)
    rows = []
    for idx in tqdm(range(len(test_images)), desc="Evaluating"):
        image = test_images[idx]
        mask = test_masks[idx]
        prob = model.predict(image[None, ...], verbose=0)[0]
        metrics = evaluate_prediction(mask, prob, threshold=cfg.get("evaluation", {}).get("threshold", 0.5))
        row = {"index": idx, **metrics}
        if len(test_meta) > idx:
            row.update(test_meta.iloc[idx].to_dict())
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "test_metrics_per_case.csv", index=False)
    summary = df[["DSC", "JI", "HD", "HD95", "ASSD"]].agg(["mean", "std"])
    summary.to_csv(output_dir / "test_metrics_summary.csv")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained model.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    args = parser.parse_args()
    run(args.config, args.weights)


if __name__ == "__main__":
    main()
