#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""Export the encoder (and optionally the full model) from a pretraining checkpoint.

Drops the optimiser state, and for the encoder file also the decoders, so the
result loads with ``DeepCBCEncoder.from_checkpoint`` and is accepted by the
fine-tuning and probing scripts.

Example
-------
    python scripts/export_encoder.py --checkpoint runs/iron_v1/checkpoint_best.pt \
        --encoder-out checkpoints/my_encoder.pt [--full-out checkpoints/my_vae.pt]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from deepcbc import DeepCBCEncoder
from deepcbc.vae import DeepCBCVAE


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="Checkpoint written by scripts/pretrain.py")
    p.add_argument("--encoder-out", required=True)
    p.add_argument("--full-out", default=None, help="Also write the full model (encoder + decoders)")
    args = p.parse_args()

    model, ckpt = DeepCBCVAE.from_checkpoint(args.checkpoint)
    provenance = {"epoch": ckpt.get("epoch"), "global_step": ckpt.get("global_step")}
    Path(args.encoder_out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.encoder_state_dict(), "config": model.config_dict(),
                "provenance": provenance}, args.encoder_out)
    enc, _ = DeepCBCEncoder.from_checkpoint(args.encoder_out)  # check it loads
    print(f"Wrote encoder ({enc.latent_dim}-d latent) to {args.encoder_out}")
    if args.full_out:
        Path(args.full_out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), "config": model.config_dict(),
                    "provenance": provenance}, args.full_out)
        print(f"Wrote full model to {args.full_out}")


if __name__ == "__main__":
    main()
