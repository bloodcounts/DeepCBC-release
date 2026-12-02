# Changelog

Every version is tagged in git, and `main` holds the latest one. The
pretraining configuration stays in `configs/`.

## v1.1.1

- `scripts/encode.py` computes in full float32 on NVIDIA GPUs too (TF32 off),
  so its latents match those computed on the CPU.

## v1.1.0

- Data preparation also reads Sysmex FCS exports (`scripts/prepare_data.py
  --input-format fcs`). FCS files contain neither the RET log-FSC parameter nor
  the PLT and RBC impedance histograms, so those views are not written (the
  histograms are added if an `OutputData.csv` is present) and are treated as
  missing. See `docs/data.md`.
- `scripts/encode.py` writes the latent representation of every sample to a CSV.
- An unreadable event file no longer stops a conversion; its channel is treated
  as missing.
- The model, its configuration and the weights are unchanged.

## v1.0.0

Accompanies *A foundation model for blood enables non-anaemic iron deficiency
detection using complete blood count data* (Nature Communications).

- Model: eleven 2D scattergrams (WDF, WNR, PLT-F, RET; 128 x 128) and two 1D
  impedance histograms (PLT, RBC), each encoded by its own CNN (EfficientNet-B0
  for 2D, a light 1D ResNet for 1D), fused by an MLP into a 256-dimensional
  Gaussian latent, and decoded back to every channel.
- Pretraining: beta-VAE objective with channel-weighted, masked reconstruction
  error and linearly annealed KL weight; batch-level channel dropout; AdamW with
  linear warm-up and exponential learning-rate decay; single GPU, bfloat16.
  Configuration: `configs/iron_v1.yaml`; details in `docs/training.md`.
- Data preparation: conversion of Sysmex XN raw exports (event lists and
  impedance histograms) into the HDF5 sample store (`scripts/prepare_data.py`).
- Downstream: iron-deficiency fine-tuning (head first, then all layers),
  inference, and linear or MLP probes of the frozen latent (sex, RhD, ABO, age).
- Weights: `deepcbc_encoder.pt` (encoder) and `deepcbc_vae.pt` (full model).
