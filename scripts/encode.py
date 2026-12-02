#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""Write the DeepCBC latent representation of every sample to a CSV.

Encodes the samples listed in a CSV (by default the ``samples.csv`` written by
``prepare_data.py``) with the frozen encoder, in float32. The output has one
row per sample: ``Sample No.``, ``analyser_datetime``, ``Channels Used``
(number of input views used), ``Missing Channels`` (the views not used, because
they are missing or masked with ``--channels-to-zero``, separated by ``;``) and
``latent_0`` ... ``latent_<D-1>``, the mean of the latent distribution (D = 256
for the released encoder). Missing views are masked out. Samples with no usable
view, or whose file cannot be read, are left out.

Example
-------
    python scripts/encode.py --encoder-checkpoint checkpoints/deepcbc_encoder.pt \
        --data-dir /data/hdf5_store --output results/latents.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch

from deepcbc import CBCDataset, DeepCBCEncoder, build_ablation_mask, build_samples, make_loader


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def encode(encoder, loader, channels_to_zero, device):
    """Return (latents [N, D], inputs present [N, C]) in loader order."""
    names_2d, names_1d = encoder.datasets_2d, encoder.datasets_1d
    latents, present = [], []
    for d2d, d1d, _, _, m2d, m1d in loader:
        abl2d, abl1d = build_ablation_mask(m2d.shape[0], channels_to_zero, names_2d, names_1d, device)
        m2d, m1d = m2d.to(device) * abl2d, m1d.to(device) * abl1d
        mu, _ = encoder([d.to(device) for d in d2d], [d.to(device) for d in d1d], m2d, m1d)
        latents.append(mu.float().cpu().numpy())
        present.append(torch.cat([m2d, m1d], dim=1).cpu().numpy() > 0.5)
    return np.concatenate(latents), np.concatenate(present)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder-checkpoint", default="checkpoints/deepcbc_encoder.pt",
                   help="Released encoder, or a checkpoint written by finetune_ferritin.py or export_encoder.py")
    p.add_argument("--data-dir", required=True, help="Root of the HDF5 sample store")
    p.add_argument("--csv", default=None,
                   help="Samples to encode, with Sample No. and analyser_datetime (or Date and Time); "
                        "default: <data-dir>/samples.csv")
    p.add_argument("--output", required=True, help="CSV to write")
    p.add_argument("--channels-to-zero", nargs="*", default=None,
                   help="Input name prefixes to mask out (default: the checkpoint's own masking, if any)")
    p.add_argument("--device", default="auto", help="auto (CUDA, then Apple MPS, then CPU), cpu, cuda or mps")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()

    device = pick_device(args.device)
    # full float32 on NVIDIA GPUs as well (PyTorch otherwise uses TF32), so results match the CPU
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    encoder, ckpt = DeepCBCEncoder.from_checkpoint(args.encoder_checkpoint, map_location="cpu")
    encoder = encoder.to(device).freeze()
    if args.channels_to_zero is None:
        args.channels_to_zero = list(ckpt.get("channels_to_zero", [])) if isinstance(ckpt, dict) else []
    print(f"encoder: latent dimension {encoder.latent_dim} | inputs masked: {args.channels_to_zero or 'none'} "
          f"| device {device}")

    csv = args.csv or str(Path(args.data_dir) / "samples.csv")
    samples = build_samples(csv, args.data_dir, require="none",
                            channels=encoder.usable_channels(args.channels_to_zero))
    if samples.empty:
        sys.exit(f"No samples in {csv} have an HDF5 file with a usable input")
    loader = make_loader(CBCDataset(args.data_dir, samples, datasets_2d=encoder.datasets_2d,
                                    datasets_1d=encoder.datasets_1d, grid_size_2d=encoder.grid_size_2d),
                         args.batch_size, num_workers=args.num_workers)
    latents, present = encode(encoder, loader, args.channels_to_zero, device)

    names = np.array(encoder.datasets_2d + encoder.datasets_1d)
    out = pd.DataFrame({
        "Sample No.": samples["Sample No."].to_numpy(),
        "analyser_datetime": samples["analyser_datetime"].to_numpy(),
        "Channels Used": present.sum(axis=1),
        "Missing Channels": [";".join(names[~row]) for row in present],
    })
    out = pd.concat([out, pd.DataFrame(latents, columns=[f"latent_{i}" for i in range(latents.shape[1])])], axis=1)
    unusable = out["Channels Used"] == 0  # e.g. a file that could not be read
    if unusable.any():
        print(f"Warning: {int(unusable.sum())} samples have no usable input and are left out")
        out = out[~unusable]

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, float_format="%.7g")
    print(f"Wrote the latents of {len(out)} samples to {path}")


if __name__ == "__main__":
    main()
