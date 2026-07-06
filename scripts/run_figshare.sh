#!/usr/bin/env bash
set -euo pipefail
python -m psoce_unet.train --config configs/figshare_meningioma.yaml
python -m psoce_unet.evaluate --config configs/figshare_meningioma.yaml --weights outputs/figshare_meningioma/best_model.keras
