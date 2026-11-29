# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""Pretraining objective: weighted per-channel reconstruction error + KL divergence."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .config import DEFAULT_WEIGHT_1D, DEFAULT_WEIGHT_2D, WEIGHTS_1D, WEIGHTS_2D


def _masked_mse(recon, target, valid, dims):
    """Mean squared error over samples whose channel is present (``valid`` = 1)."""
    if valid is None:
        return F.mse_loss(recon, target)
    n_valid = valid.sum()
    if n_valid == 0:
        return recon.new_zeros(())
    per_sample = F.mse_loss(recon, target, reduction="none").mean(dim=dims)
    return (per_sample * valid).sum() / n_valid


def vae_loss(
    recon_2d: List[torch.Tensor],
    recon_1d: List[torch.Tensor],
    target_2d: List[torch.Tensor],
    target_1d: List[torch.Tensor],
    mu: torch.Tensor,
    logvar: torch.Tensor,
    datasets_2d: Sequence[str],
    datasets_1d: Sequence[str],
    kl_weight: float,
    recon_weight: float,
    mask_2d: Optional[torch.Tensor] = None,
    mask_1d: Optional[torch.Tensor] = None,
    weights_2d: Optional[Dict[str, float]] = None,
    weights_1d: Optional[Dict[str, float]] = None,
) -> Dict[str, torch.Tensor]:
    """Loss terms for one batch.

    ``total_loss = recon_weight * sum_c(w_c * MSE_c) + kl_weight * KL``, where the
    MSE of each channel ``c`` is taken over the samples in which that channel is
    present (``mask``) and ``w_c`` balances the channels' scales. KL is the mean
    over samples and latent dimensions of the divergence from a standard normal.
    """
    weights_2d = WEIGHTS_2D if weights_2d is None else weights_2d
    weights_1d = WEIGHTS_1D if weights_1d is None else weights_1d
    out: Dict[str, torch.Tensor] = {}
    terms_2d, terms_1d = [], []
    for i, (r, t, name) in enumerate(zip(recon_2d, target_2d, datasets_2d)):
        valid = mask_2d[:, i] if mask_2d is not None else None
        term = _masked_mse(r, t, valid, (-1, -2)) * weights_2d.get(name, DEFAULT_WEIGHT_2D)
        out[f"recon_2d_{name}"] = term
        terms_2d.append(term)
    for i, (r, t, name) in enumerate(zip(recon_1d, target_1d, datasets_1d)):
        valid = mask_1d[:, i] if mask_1d is not None else None
        term = _masked_mse(r, t, valid, (-1,)) * weights_1d.get(name, DEFAULT_WEIGHT_1D)
        out[f"recon_1d_{name}"] = term
        terms_1d.append(term)
    zero = mu.new_zeros(())
    out["recon_loss_2d_total"] = sum(terms_2d, zero)
    out["recon_loss_1d_total"] = sum(terms_1d, zero)
    out["recon_loss_total"] = out["recon_loss_2d_total"] + out["recon_loss_1d_total"]
    out["kl_loss"] = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp().clamp(min=1e-8))
    out["total_loss"] = out["recon_loss_total"] * recon_weight + out["kl_loss"] * kl_weight
    return out
