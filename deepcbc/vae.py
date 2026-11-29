# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""The full DeepCBC model used for self-supervised pretraining.

:class:`DeepCBCVAE` extends :class:`~deepcbc.model.DeepCBCEncoder` with one
decoder per input channel. The encoder outputs the mean and log-variance of a
Gaussian latent; a sample from it is decoded back to every channel. After
pretraining only the encoder is needed (see ``scripts/export_encoder.py``).
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn

from .config import DECODER_1D_CHANNELS, DECODER_2D_CHANNELS, GRID_SIZE_2D
from .model import DeepCBCEncoder

HISTOGRAM_LENGTH = 128


# ---------------------------------------------------------------------------
# Decoder blocks
# ---------------------------------------------------------------------------
class ResBlockUp2D(nn.Module):
    """Residual block that doubles the spatial size (bilinear upsampling + 2 convs)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(self.up(x))))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResBlockUp1D(nn.Module):
    """1D counterpart of :class:`ResBlockUp2D` (linear upsampling)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="linear", align_corners=False)
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(in_channels, out_channels, kernel_size=1, padding=0),
            nn.BatchNorm1d(out_channels),
        )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(self.up(x))))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class Decoder2D(nn.Module):
    """Latent -> one 2D scattergram: MLP to a small feature map, then upsampling blocks."""

    def __init__(self, latent_dim: int, channels: Sequence[int] = DECODER_2D_CHANNELS,
                 output_size: int = GRID_SIZE_2D):
        super().__init__()
        self.initial_channels = channels[0]
        self.initial_size = output_size // (2 ** (len(channels) - 1))
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(inplace=True),
            nn.Linear(latent_dim, self.initial_channels * self.initial_size ** 2),
            nn.ReLU(inplace=True),
        )
        self.layers = nn.ModuleList(ResBlockUp2D(channels[i], channels[i + 1])
                                    for i in range(len(channels) - 1))
        self.final_conv = nn.Conv2d(channels[-1], 1, kernel_size=3, padding=1)

    def forward(self, z):
        x = self.fc(z).view(-1, self.initial_channels, self.initial_size, self.initial_size)
        for layer in self.layers:
            x = layer(x)
        return self.final_conv(x).squeeze(1)  # [B, H, W]


class Decoder1D(nn.Module):
    """Latent -> one 1D histogram."""

    def __init__(self, latent_dim: int, channels: Sequence[int] = DECODER_1D_CHANNELS,
                 output_length: int = HISTOGRAM_LENGTH):
        super().__init__()
        self.initial_channels = channels[0]
        self.initial_size = output_length // (2 ** (len(channels) - 1))
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(inplace=True),
            nn.Linear(latent_dim, self.initial_channels * self.initial_size),
            nn.ReLU(inplace=True),
        )
        self.layers = nn.ModuleList(ResBlockUp1D(channels[i], channels[i + 1])
                                    for i in range(len(channels) - 1))
        self.final_conv = nn.Conv1d(channels[-1], 1, kernel_size=3, padding=1)

    def forward(self, z):
        x = self.fc(z).view(-1, self.initial_channels, self.initial_size)
        for layer in self.layers:
            x = layer(x)
        return self.final_conv(x).squeeze(1)  # [B, L]


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------
class DeepCBCVAE(DeepCBCEncoder):
    """Encoder + per-channel decoders, trained as a beta-VAE.

    ``channel_dropout`` is the probability, during training, of dropping each
    input channel for a whole batch (its features are set to zero before the
    encoder MLP) so that the model learns to cope with missing channels. The
    reconstruction targets are unaffected.
    """

    def __init__(
        self,
        datasets_2d: Optional[List[str]] = None,
        datasets_1d: Optional[List[str]] = None,
        latent_dim: int = 256,
        encoder_hidden_dim: int = 2048,
        encoder_num_layers: int = 1,
        decoder_2d_channels: Sequence[int] = DECODER_2D_CHANNELS,
        decoder_1d_channels: Sequence[int] = DECODER_1D_CHANNELS,
        grid_size_2d: int = GRID_SIZE_2D,
        channel_dropout: float = 0.0,
        pretrained_backbones: bool = False,
    ):
        super().__init__(datasets_2d=datasets_2d, datasets_1d=datasets_1d, latent_dim=latent_dim,
                         encoder_hidden_dim=encoder_hidden_dim, encoder_num_layers=encoder_num_layers,
                         pretrained_backbones=pretrained_backbones, grid_size_2d=grid_size_2d)
        self.channel_dropout = channel_dropout
        self.decoders_2d = nn.ModuleList(
            Decoder2D(latent_dim, decoder_2d_channels, grid_size_2d) for _ in self.datasets_2d)
        self.decoders_1d = nn.ModuleList(
            Decoder1D(latent_dim, decoder_1d_channels) for _ in self.datasets_1d)

    def _dropout_mask(self, mask: Optional[torch.Tensor], n: int, batch: int, device) -> Optional[torch.Tensor]:
        """Combine a channel-availability mask with batch-level channel dropout."""
        if not (self.training and self.channel_dropout > 0 and n > 0):
            return mask
        keep = (torch.rand(n, device=device) >= self.channel_dropout).float().expand(batch, n)
        return keep if mask is None else mask * keep

    def forward(
        self,
        densities_2d: List[torch.Tensor],
        densities_1d: List[torch.Tensor],
        channel_mask_2d: Optional[torch.Tensor] = None,
        channel_mask_1d: Optional[torch.Tensor] = None,
    ):
        """Return ``(recon_2d, recon_1d, mu, logvar)``."""
        ref = densities_2d[0] if densities_2d else densities_1d[0]
        batch, device = ref.shape[0], ref.device
        m2d = self._dropout_mask(channel_mask_2d, self.num_2d, batch, device)
        m1d = self._dropout_mask(channel_mask_1d, self.num_1d, batch, device)
        mu, logvar = self.encoder(self.extract_features(densities_2d, densities_1d, m2d, m1d))
        z = mu + torch.randn_like(logvar) * torch.exp(0.5 * logvar)  # reparameterisation
        return ([dec(z) for dec in self.decoders_2d], [dec(z) for dec in self.decoders_1d], mu, logvar)

    def encoder_state_dict(self) -> dict:
        """State dict of the encoder part only (what the released encoder checkpoint holds)."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith(("decoders_2d.", "decoders_1d."))}

    @classmethod
    def from_checkpoint(cls, path, map_location="cpu", **kwargs):
        """Build a model matching a full DeepCBC checkpoint and load its weights (strict)."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = dict(ckpt.get("config", {}))
        model = cls(datasets_2d=cfg.get("datasets_2d"), datasets_1d=cfg.get("datasets_1d"),
                    latent_dim=int(cfg.get("latent_dim", 256)),
                    encoder_hidden_dim=int(cfg.get("encoder_hidden_dim", 2048)),
                    encoder_num_layers=int(cfg.get("encoder_num_layers", 1)),
                    grid_size_2d=int(cfg.get("grid_size_2d", GRID_SIZE_2D)), **kwargs)
        state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
        model.load_state_dict(state, strict=True)
        return model.to(map_location), ckpt
