# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""Configuration for the released DeepCBC encoder.

These values must match the architecture the released checkpoint was trained
with.
"""

from __future__ import annotations

# --------------------------------------------------------------------------
# Input channels (CBC cytometry scattergrams / histograms)
# --------------------------------------------------------------------------
# 2D scattergrams (each a GRID_SIZE_2D x GRID_SIZE_2D density image)
DATASETS_2D = [
    "pltf_fsc_sfl", "pltf_fsc_ssc", "pltf_ssc_sfl",
    "ret_fsc_sflx2", "ret_fsclog_sfl",
    "wdf_fsc_sfl", "wdf_fsc_ssc", "wdf_ssc_sfl",
    "wnr_fsc_sfl", "wnr_fsc_ssc", "wnr_ssc_sfl",
]

# 1D histograms
DATASETS_1D = [
    "plt_raw", "rbc_raw",
]

GRID_SIZE_2D = 128  # 2D scattergrams are resized to this resolution

# --------------------------------------------------------------------------
# Model architecture (must match the released checkpoint)
# --------------------------------------------------------------------------
LATENT_DIM = 256          # dimension of the latent space
ENCODER_HIDDEN_DIM = 2048  # width of the encoder MLP
ENCODER_NUM_LAYERS = 1     # number of hidden layers in the encoder MLP

CNN2D_OUTPUT_DIM = 128  # features per 2D scattergram (EfficientNet-B0 head)
CNN1D_OUTPUT_DIM = 16   # features per 1D histogram (LightResNet1D head)

# 1D CNN channel widths
CNN1D_INITIAL_CHANNELS = 32
CNN1D_LAYER1_CHANNELS = 64
CNN1D_LAYER2_CHANNELS = 128

# --------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------
SEED = 47

# --------------------------------------------------------------------------
# Decoders and reconstruction loss (pretraining)
# --------------------------------------------------------------------------
DECODER_2D_CHANNELS = (128, 128, 64, 32, 16)  # 4 upsampling blocks: 8x8 -> 128x128
DECODER_1D_CHANNELS = (128, 64, 32, 16, 8)    # 4 upsampling blocks: 8 -> 128

# Per-channel weights of the reconstruction loss (balance the channels' MSE scales)
WEIGHTS_2D = {
    "pltf_fsc_sfl": 2.07495, "pltf_fsc_ssc": 2.6133, "pltf_ssc_sfl": 1.7954,
    "ret_fsc_sflx2": 13.1824, "ret_fsclog_sfl": 30.5073,
    "wdf_fsc_sfl": 4.18615, "wdf_fsc_ssc": 3.9087, "wdf_ssc_sfl": 3.50385,
    "wnr_fsc_sfl": 3.91465, "wnr_fsc_ssc": 4.72515, "wnr_ssc_sfl": 3.5366,
}
WEIGHTS_1D = {"plt_raw": 52.6476, "rbc_raw": 173.9525}
DEFAULT_WEIGHT_2D = 7.0
DEFAULT_WEIGHT_1D = 42.0
