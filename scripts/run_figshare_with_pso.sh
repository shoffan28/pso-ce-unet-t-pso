#!/usr/bin/env bash
set -euo pipefail
python -m psoce_unet.train --config configs/figshare_meningioma.yaml --run-pso
