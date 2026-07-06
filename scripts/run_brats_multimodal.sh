#!/usr/bin/env bash
set -euo pipefail
python -m psoce_unet.train --config configs/brats2021_multimodal.yaml
python -m psoce_unet.evaluate --config configs/brats2021_multimodal.yaml --weights outputs/brats2021_multimodal/best_model.keras
