"""Training entry point for PSO-CE + U-Net-T-PSO."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import load_brats2021_arrays, load_figshare_arrays, make_tf_dataset, split_arrays
from .metrics import dice_coef_tf, dice_loss, jaccard_index_tf
from .model import build_unet
from .preprocessing import PSOCEConfig
from .pso import PSOHyperConfig, run_pso_hyperparameter_search
from .utils import ensure_dir, load_config, save_json, set_global_seed


def load_experiment_data(cfg: dict):
    data_cfg = cfg["data"]
    psoce_cfg = PSOCEConfig(**cfg.get("psoce", {}))

    if data_cfg["dataset"].lower() == "figshare":
        images, masks, metadata = load_figshare_arrays(
            root=data_cfg["root"],
            tumor_class=data_cfg.get("tumor_class"),
            image_size=cfg["training"].get("image_size", 256),
            apply_psoce=cfg["preprocessing"].get("apply_psoce", True),
            psoce_config=psoce_cfg,
            output_channels=data_cfg.get("output_channels", 3),
        )
    elif data_cfg["dataset"].lower() == "brats2021":
        images, masks, metadata = load_brats2021_arrays(
            images_slice_path=data_cfg["images_slice_path"],
            images_mask_path=data_cfg["images_mask_path"],
            modalities=data_cfg.get("modalities", ["FLAIR"]),
            image_size=cfg["training"].get("image_size", 256),
            apply_psoce=cfg["preprocessing"].get("apply_psoce", True),
            psoce_config=psoce_cfg,
        )
    else:
        raise ValueError(f"Unsupported dataset: {data_cfg['dataset']}")

    split_cfg = cfg.get("split", {})
    return split_arrays(
        images,
        masks,
        metadata,
        train_size=split_cfg.get("train_size", 0.8),
        val_size=split_cfg.get("val_size", 0.1),
        test_size=split_cfg.get("test_size", 0.1),
        seed=cfg.get("seed", 42),
    )


def compile_model(input_shape, learning_rate: float, dropout_rate: float, cfg: dict) -> tf.keras.Model:
    model_cfg = cfg.get("model", {})
    model = build_unet(
        input_shape=input_shape,
        dropout_rate=dropout_rate,
        filters=tuple(model_cfg.get("filters", [64, 128, 256, 512])),
        bottleneck_filters=model_cfg.get("bottleneck_filters", 1024),
        use_batchnorm=model_cfg.get("use_batchnorm", True),
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss=dice_loss,
        metrics=[dice_coef_tf, jaccard_index_tf, "accuracy"],
    )
    return model


def train_once(cfg: dict, data_splits: dict, learning_rate: float, dropout_rate: float, output_dir: Path):
    train_images, train_masks, _ = data_splits["train"]
    val_images, val_masks, _ = data_splits["val"]

    train_cfg = cfg["training"]
    train_ds = make_tf_dataset(
        train_images,
        train_masks,
        batch_size=train_cfg.get("batch_size", 8),
        shuffle=True,
        seed=cfg.get("seed", 42),
    )
    val_ds = make_tf_dataset(
        val_images,
        val_masks,
        batch_size=train_cfg.get("batch_size", 8),
        shuffle=False,
        seed=cfg.get("seed", 42),
    )

    model = compile_model(train_images.shape[1:], learning_rate, dropout_rate, cfg)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_dir / "best_model.keras"),
            monitor="val_dice_coef_tf",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(output_dir / "training_log.csv")),
    ]
    if train_cfg.get("early_stopping", True):
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_dice_coef_tf",
                mode="max",
                patience=train_cfg.get("patience", 10),
                restore_best_weights=True,
            )
        )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=train_cfg.get("epochs", 50),
        callbacks=callbacks,
        verbose=1,
    )
    model.save(output_dir / "final_model.keras")
    return model, history


def run(config_path: str, run_pso: bool = False):
    cfg = load_config(config_path)
    set_global_seed(cfg.get("seed", 42))
    output_dir = ensure_dir(cfg.get("output_dir", "outputs/experiment"))
    save_json(cfg, output_dir / "config_used.json")

    data_splits = load_experiment_data(cfg)

    if run_pso:
        pso_cfg = PSOHyperConfig(**cfg.get("pso_hyper", {}))
        train_cfg = cfg["training"]

        def objective(lr: float, dropout: float) -> float:
            tmp_dir = ensure_dir(output_dir / "pso_tmp" / f"lr_{lr:.2e}_drop_{dropout:.3f}")
            _, history = train_once(
                cfg,
                data_splits,
                learning_rate=lr,
                dropout_rate=dropout,
                output_dir=tmp_dir,
            )
            val_dice = max(history.history.get("val_dice_coef_tf", [0.0]))
            val_ji = max(history.history.get("val_jaccard_index_tf", [0.0]))
            return float((val_dice + val_ji) / 2.0)

        best, log_df = run_pso_hyperparameter_search(
            objective_fn=objective,
            config=pso_cfg,
            log_path=output_dir / "pso_hyperparameter_log.csv",
        )
        save_json(best, output_dir / "selected_hyperparameters.json")
        learning_rate = best["learning_rate"]
        dropout_rate = best["dropout"]
    else:
        learning_rate = cfg["training"].get("learning_rate", 1e-4)
        dropout_rate = cfg["training"].get("dropout_rate", 0.15)
        save_json(
            {"learning_rate": learning_rate, "dropout": dropout_rate, "fitness": None},
            output_dir / "selected_hyperparameters.json",
        )

    train_once(cfg, data_splits, learning_rate, dropout_rate, output_dir)


def main():
    parser = argparse.ArgumentParser(description="Train PSO-CE + U-Net-T-PSO model.")
    parser.add_argument("--config", required=True, help="Path to YAML configuration file.")
    parser.add_argument("--run-pso", action="store_true", help="Run PSO search for LR/dropout before final training.")
    args = parser.parse_args()
    run(args.config, run_pso=args.run_pso)


if __name__ == "__main__":
    main()
