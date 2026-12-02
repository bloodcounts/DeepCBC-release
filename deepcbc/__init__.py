# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""DeepCBC: an encoder for raw complete blood count (CBC) cytometry data.

Per-channel CNN feature extractors and an MLP map a sample's Sysmex
scattergrams and histograms to a compact latent representation. The package
also provides the full model with decoders used for pretraining
(:class:`DeepCBCVAE`), HDF5 data loading, a linear classification head and the
metrics used by the scripts in ``scripts/``.
"""

from __future__ import annotations

__version__ = "1.1.0"

from . import config
from .data import (
    CBCDataset,
    build_ablation_mask,
    build_samples,
    get_folder_path,
    make_loader,
)
from .metrics import binary_metrics, format_metrics
from .model import DeepCBCEncoder, EfficientNet2D, LatentEncoder, LightResNet1D, LinearHead
from .vae import DeepCBCVAE

__all__ = [
    "__version__",
    "config",
    "DeepCBCEncoder",
    "DeepCBCVAE",
    "EfficientNet2D",
    "LightResNet1D",
    "LatentEncoder",
    "LinearHead",
    "CBCDataset",
    "build_samples",
    "make_loader",
    "build_ablation_mask",
    "get_folder_path",
    "binary_metrics",
    "format_metrics",
]
