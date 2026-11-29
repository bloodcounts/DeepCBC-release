# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""DeepCBC encoder.

Per-channel CNN feature extractors (EfficientNet-B0 for 2D scattergrams, a
light 1D ResNet for histograms) feed an MLP that maps the concatenated features
to a compact latent representation. Module attribute names (`cnn2d_models`,
`cnn1d_models`, `encoder`) match those in the released checkpoint so the
weights load directly.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from .config import (
    GRID_SIZE_2D,
    CNN1D_INITIAL_CHANNELS,
    CNN1D_LAYER1_CHANNELS,
    CNN1D_LAYER2_CHANNELS,
    CNN1D_OUTPUT_DIM,
    CNN2D_OUTPUT_DIM,
    DATASETS_1D,
    DATASETS_2D,
    ENCODER_HIDDEN_DIM,
    ENCODER_NUM_LAYERS,
    LATENT_DIM,
)


# ---------------------------------------------------------------------------
# 2D feature extractor
# ---------------------------------------------------------------------------
class EfficientNet2D(nn.Module):
    """EfficientNet-B0 adapted to a single-channel density image.

    With ``pretrained=True`` (used to start pretraining) the backbone is
    initialised from ImageNet weights and the first convolution's RGB filters
    are averaged into one input channel. When loading a DeepCBC checkpoint the
    initialisation does not matter, so no download is needed.
    """

    def __init__(self, output_dim: int = CNN2D_OUTPUT_DIM, pretrained: bool = False):
        super().__init__()
        self.efficient_net = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)

        original_conv = self.efficient_net.features[0][0]
        new_conv = nn.Conv2d(
            1,
            original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=original_conv.bias is not None,
        )
        with torch.no_grad():
            new_conv.weight.copy_(original_conv.weight.mean(dim=1, keepdim=True))
        self.efficient_net.features[0][0] = new_conv

        self.efficient_net.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(1280, output_dim),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = x.unsqueeze(1)  # [B, 1, H, W]
        x = self.efficient_net(x)
        return self.relu(x)


# ---------------------------------------------------------------------------
# 1D feature extractor
# ---------------------------------------------------------------------------
class _SEBlock1D(nn.Module):
    def __init__(self, channel, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)


class _ResBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.se = _SEBlock1D(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.se(out)
        out += self.shortcut(x)
        return F.relu(out)


class LightResNet1D(nn.Module):
    """Lightweight 1D ResNet with squeeze-and-excitation blocks."""

    def __init__(
        self,
        num_classes: int = CNN1D_OUTPUT_DIM,
        initial_channels: int = CNN1D_INITIAL_CHANNELS,
        layer1_channels: int = CNN1D_LAYER1_CHANNELS,
        layer2_channels: int = CNN1D_LAYER2_CHANNELS,
    ):
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv1d(1, initial_channels, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(initial_channels),
            nn.ReLU(inplace=True),
        )
        self.layer1 = _ResBlock1D(initial_channels, layer1_channels, stride=2)
        self.layer2 = _ResBlock1D(layer1_channels, layer2_channels, stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        fc_hidden = layer2_channels // 2
        self.fc = nn.Sequential(
            nn.Linear(layer2_channels, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(fc_hidden, num_classes),
        )

    def forward(self, x):
        x = x.unsqueeze(1)  # [B, 1, L]
        x = self.initial(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x).view(x.size(0), -1)
        return self.fc(x)


# ---------------------------------------------------------------------------
# Latent encoder
# ---------------------------------------------------------------------------
class LatentEncoder(nn.Module):
    """MLP mapping the concatenated per-channel features to the latent space."""

    def __init__(
        self,
        input_size: int,
        hidden_dim: int = ENCODER_HIDDEN_DIM,
        num_layers: int = ENCODER_NUM_LAYERS,
        latent_dim: int = LATENT_DIM,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        layers = [
            nn.Linear(input_size, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
        ]
        for _ in range(num_layers - 1):
            layers += [
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
            ]
        self.shared_layers = nn.Sequential(*layers)
        self.proj = nn.Linear(hidden_dim, latent_dim * 2)

    def forward(self, x):
        x = self.shared_layers(x)
        x = self.proj(x)
        latent = x[:, : self.latent_dim].clamp(min=-10, max=10)
        aux = x[:, self.latent_dim:].clamp(min=-20, max=20)
        return latent, aux


# ---------------------------------------------------------------------------
# Combined encoder
# ---------------------------------------------------------------------------
class DeepCBCEncoder(nn.Module):
    """Encoder: per-channel CNNs + latent encoder MLP -> latent representation.

    Args:
        datasets_2d: ordered list of 2D channel names (defines number of 2D CNNs).
        datasets_1d: ordered list of 1D channel names (defines number of 1D CNNs).
        latent_dim / encoder_hidden_dim / encoder_num_layers: encoder MLP shape.
        pretrained_backbones: initialise the 2D CNNs from ImageNet weights.
        grid_size_2d: resolution of the 2D inputs (stored with the model so data
            loaders can match it).
    """

    def __init__(
        self,
        datasets_2d: Optional[List[str]] = None,
        datasets_1d: Optional[List[str]] = None,
        latent_dim: int = LATENT_DIM,
        encoder_hidden_dim: int = ENCODER_HIDDEN_DIM,
        encoder_num_layers: int = ENCODER_NUM_LAYERS,
        cnn2d_output_dim: int = CNN2D_OUTPUT_DIM,
        cnn1d_output_dim: int = CNN1D_OUTPUT_DIM,
        pretrained_backbones: bool = False,
        grid_size_2d: int = GRID_SIZE_2D,
    ):
        super().__init__()
        self.grid_size_2d = grid_size_2d  # input resolution the 2D views are resized to
        self.cnn2d_output_dim, self.cnn1d_output_dim = cnn2d_output_dim, cnn1d_output_dim
        self.datasets_2d = list(DATASETS_2D if datasets_2d is None else datasets_2d)
        self.datasets_1d = list(DATASETS_1D if datasets_1d is None else datasets_1d)
        self.num_2d = len(self.datasets_2d)
        self.num_1d = len(self.datasets_1d)
        self.latent_dim = latent_dim

        self.cnn2d_models = nn.ModuleList(
            [EfficientNet2D(output_dim=cnn2d_output_dim, pretrained=pretrained_backbones)
             for _ in range(self.num_2d)]
        )
        self.cnn1d_models = nn.ModuleList(
            [LightResNet1D(num_classes=cnn1d_output_dim) for _ in range(self.num_1d)]
        )

        self.total_features = cnn2d_output_dim * self.num_2d + cnn1d_output_dim * self.num_1d
        self.encoder = LatentEncoder(
            self.total_features,
            hidden_dim=encoder_hidden_dim,
            num_layers=encoder_num_layers,
            latent_dim=latent_dim,
        )

    def extract_features(
        self,
        densities_2d: List[torch.Tensor],
        densities_1d: List[torch.Tensor],
        channel_mask_2d: Optional[torch.Tensor] = None,
        channel_mask_1d: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Concatenate per-channel CNN features, applying optional channel masks.

        A channel mask is a (batch, num_channels) tensor with 1.0 for available
        channels and 0.0 for missing channels. Missing channels contribute a
        zero feature vector, so the encoder tolerates absent channels at inference.
        """
        features = []
        for i, density in enumerate(densities_2d):
            feat = self.cnn2d_models[i](density)
            if channel_mask_2d is not None:
                feat = feat * channel_mask_2d[:, i].unsqueeze(1)
            features.append(feat)
        for i, density in enumerate(densities_1d):
            feat = self.cnn1d_models[i](density)
            if channel_mask_1d is not None:
                feat = feat * channel_mask_1d[:, i].unsqueeze(1)
            features.append(feat)
        return torch.cat(features, dim=1)

    def forward(
        self,
        densities_2d: List[torch.Tensor],
        densities_1d: List[torch.Tensor],
        channel_mask_2d: Optional[torch.Tensor] = None,
        channel_mask_1d: Optional[torch.Tensor] = None,
    ):
        feats = self.extract_features(densities_2d, densities_1d,
                                      channel_mask_2d, channel_mask_1d)
        return self.encoder(feats)

    # -- checkpoint loading --------------------------------------------------
    def load_encoder_checkpoint(self, path, map_location="cpu"):
        """Load encoder weights from a checkpoint file.

        Accepts either a raw state_dict or a dict with a 'model_state_dict' key
        (the released checkpoint and checkpoints written by
        ``scripts/finetune_ferritin.py``), and tolerates a leading
        '_orig_mod.' prefix (from torch.compile). Loading uses
        ``weights_only=True``, so no arbitrary code is unpickled.
        """
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        self.load_encoder_state(ckpt)
        return ckpt if isinstance(ckpt, dict) else {}

    def load_encoder_state(self, ckpt):
        """Load encoder weights from an already loaded checkpoint dict or state_dict."""
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        clean = {k.replace("_orig_mod.", ""): v for k, v in state.items()
                 if not k.replace("_orig_mod.", "").startswith(("decoders_2d.", "decoders_1d."))}
        result = self.load_state_dict(clean, strict=False)
        missing = [k for k in result.missing_keys]
        unexpected = [k for k in result.unexpected_keys]
        if missing:
            raise RuntimeError(f"Checkpoint is missing encoder weights: {missing[:8]}")
        if unexpected:
            print(f"Warning: ignoring {len(unexpected)} unexpected keys "
                  f"(e.g. {unexpected[:3]})")

    @classmethod
    def from_checkpoint(cls, path, map_location="cpu"):
        """Build an encoder whose shape matches the checkpoint, and load it.

        The latent dimension and the channel lists are read from the
        checkpoint's metadata (``config`` for encoder checkpoints, top-level
        keys for checkpoints from ``scripts/finetune_ferritin.py``), falling
        back to the shape of the final encoder layer and ``deepcbc.config``.
        Returns ``(model, checkpoint_dict)``.
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        meta = dict(ckpt.get("config", {})) if isinstance(ckpt, dict) else {}
        for key in ("latent_dim", "datasets_2d", "datasets_1d"):
            if isinstance(ckpt, dict) and key in ckpt:
                meta.setdefault(key, ckpt[key])
        if "latent_dim" not in meta:
            state = ckpt.get("model_state_dict", ckpt)
            proj = next(v for k, v in state.items() if k.endswith("encoder.proj.weight"))
            meta["latent_dim"] = proj.shape[0] // 2
        model = cls(
            datasets_2d=meta.get("datasets_2d"),
            datasets_1d=meta.get("datasets_1d"),
            latent_dim=int(meta["latent_dim"]),
            encoder_hidden_dim=int(meta.get("encoder_hidden_dim", ENCODER_HIDDEN_DIM)),
            encoder_num_layers=int(meta.get("encoder_num_layers", ENCODER_NUM_LAYERS)),
            grid_size_2d=int(meta.get("grid_size_2d", GRID_SIZE_2D)),
            cnn2d_output_dim=int(meta.get("cnn2d_output_dim", CNN2D_OUTPUT_DIM)),
            cnn1d_output_dim=int(meta.get("cnn1d_output_dim", CNN1D_OUTPUT_DIM)),
        )
        model.load_encoder_state(ckpt)
        return model.to(map_location), ckpt

    def config_dict(self) -> dict:
        """Architecture metadata stored with checkpoints so they can be rebuilt."""
        return {
            "latent_dim": self.latent_dim,
            "encoder_hidden_dim": self.encoder.shared_layers[0].out_features,
            "encoder_num_layers": sum(isinstance(m, nn.Linear) for m in self.encoder.shared_layers),
            "datasets_2d": list(self.datasets_2d),
            "datasets_1d": list(self.datasets_1d),
            "grid_size_2d": self.grid_size_2d,
            "cnn2d_output_dim": self.cnn2d_output_dim,
            "cnn1d_output_dim": self.cnn1d_output_dim,
        }

    def usable_channels(self, channels_to_zero=()) -> List[str]:
        """Input channels that are not masked out by the given name prefixes."""
        prefixes = tuple(p.lower() for p in channels_to_zero or ())
        return [c for c in self.datasets_2d + self.datasets_1d if not (prefixes and c.lower().startswith(prefixes))]

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False
        self.eval()
        return self


# ---------------------------------------------------------------------------
# Classification head
# ---------------------------------------------------------------------------
class LinearHead(nn.Module):
    """Linear classification head on the latent representation (one logit)."""

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.linear = nn.Linear(latent_dim, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)
