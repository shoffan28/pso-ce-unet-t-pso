"""Particle Swarm Optimization for U-Net learning-rate and dropout selection."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class PSOHyperConfig:
    lr_min: float = 1e-5
    lr_max: float = 1e-2
    dropout_min: float = 0.0
    dropout_max: float = 0.5
    num_particles: int = 5
    num_iterations: int = 10
    inertia: float = 0.7
    cognitive: float = 1.5
    social: float = 1.5
    seed: int = 42


def run_pso_hyperparameter_search(
    objective_fn: Callable[[float, float], float],
    config: PSOHyperConfig,
    log_path: str | Path | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Maximize an objective over learning rate and dropout.

    Parameters
    ----------
    objective_fn:
        Function accepting `(learning_rate, dropout_rate)` and returning a scalar fitness.
    config:
        PSO settings.
    log_path:
        Optional CSV path for saving the search trajectory.
    """
    rng = np.random.default_rng(config.seed)
    lower = np.array([config.lr_min, config.dropout_min], dtype=np.float64)
    upper = np.array([config.lr_max, config.dropout_max], dtype=np.float64)

    positions = lower + (upper - lower) * rng.random((config.num_particles, 2))
    velocities = np.zeros_like(positions)

    personal_best = positions.copy()
    personal_best_scores = np.full(config.num_particles, -np.inf, dtype=np.float64)

    rows = []
    global_best = positions[0].copy()
    global_best_score = -np.inf

    for iteration in range(config.num_iterations):
        for particle_id in range(config.num_particles):
            lr, dropout = positions[particle_id]
            score = float(objective_fn(float(lr), float(dropout)))
            row = {
                "iteration": iteration + 1,
                "particle": particle_id,
                "learning_rate": float(lr),
                "dropout": float(dropout),
                "fitness": score,
            }
            rows.append(row)

            if score > personal_best_scores[particle_id]:
                personal_best_scores[particle_id] = score
                personal_best[particle_id] = positions[particle_id]

            if score > global_best_score:
                global_best_score = score
                global_best = positions[particle_id].copy()

        r1 = rng.random((config.num_particles, 2))
        r2 = rng.random((config.num_particles, 2))
        velocities = (
            config.inertia * velocities
            + config.cognitive * r1 * (personal_best - positions)
            + config.social * r2 * (global_best - positions)
        )
        positions = np.clip(positions + velocities, lower, upper)

    log_df = pd.DataFrame(rows)
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_df.to_csv(log_path, index=False)

    best = {
        "learning_rate": float(global_best[0]),
        "dropout": float(global_best[1]),
        "fitness": float(global_best_score),
    }
    return best, log_df
