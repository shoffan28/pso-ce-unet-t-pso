# PSO-CE + U-Net-T-PSO for Brain Tumor Segmentation

This repository provides a reproducible implementation template for a sequential dual-stage brain tumor segmentation pipeline:

1. **PSO-based contrast enhancement (PSO-CE)** using CLAHE followed by an optimized power-law transformation.
2. **U-Net-T-PSO** using Particle Swarm Optimization to select the learning rate and dropout rate for a U-Net segmentation model.

The code is organized for experiments on:

- Figshare Brain Tumor Segmentation (FBTS) data with `Meningioma`, `Glioma`, and `Pituitary` classes.
- BraTS 2021 slice data using either a single modality or multimodal stacked inputs.

> This repository does not include the datasets or trained weights. Follow each dataset's license and data-access procedure.

## Repository structure

```text
configs/                  YAML configuration files
scripts/                  Example run scripts
splits/                   Patient/subject split manifests, not included by default
src/psoce_unet/           Main source code
outputs/                  Experiment outputs, ignored by Git
logs/                     Training and PSO logs, ignored by Git
```

## Installation

```bash
conda create -n psoce-unet python=3.9 -y
conda activate psoce-unet
pip install -r requirements.txt
```

For GPU training, install a TensorFlow build compatible with your CUDA/cuDNN environment. The manuscript experiments used TensorFlow 2.10 and NVIDIA A100-SXM4-40GB GPUs.

## Expected dataset layouts

### Figshare / FBTS

```text
/path/to/Brain_Class/
  images/
    Meningioma/*.png
    Glioma/*.png
    Pituitary/*.png
  masks/
    Meningioma/*.png
    Glioma/*.png
    Pituitary/*.png
```

### BraTS 2021 slice format

Single-modality slice layout:

```text
/path/to/Images_Slice/
  subject_or_slice_id/
    FLAIR.png
    T1.png
    T1CE.png
    T2.png
/path/to/Images_Mask/
  subject_or_slice_id/
    FLAIR_masked.png
    T1_masked.png
    T1CE_masked.png
    T2_masked.png
```

For multimodal inputs, the loader stacks modalities in the order specified in the config, for example `[FLAIR, T1, T1CE, T2]`.

## Example commands

Train on Figshare Meningioma:

```bash
python -m psoce_unet.train --config configs/figshare_meningioma.yaml
```

Run PSO hyperparameter search:

```bash
python -m psoce_unet.train --config configs/figshare_meningioma.yaml --run-pso
```

Evaluate a trained model:

```bash
python -m psoce_unet.evaluate \
  --config configs/figshare_meningioma.yaml \
  --weights outputs/figshare_meningioma/best_model.keras
```

Generate qualitative segmentation/error-overlay figures:

```bash
python -m psoce_unet.visualize \
  --config configs/figshare_meningioma.yaml \
  --weights outputs/figshare_meningioma/best_model.keras \
  --num-samples 6
```

## Reproducibility notes

- Keep patient-level or subject-level split files in `splits/`.
- Do not perform slice extraction or augmentation before splitting by patient/subject.
- Save PSO search logs, selected hyperparameters, random seeds, and config files with each experiment.
- The held-out test partition should not be used during PSO search or model selection.

## Citation

Add the manuscript citation here after publication.
