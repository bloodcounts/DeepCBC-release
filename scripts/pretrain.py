#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""Pretrain the full DeepCBC model (encoder + decoders) on unlabelled CBC data.

Settings come from a YAML file in ``configs/``; the options below override it.
Checkpoints (``checkpoint_latest.pt``, ``checkpoint_best.pt``), the resolved
configuration and a per-epoch metrics history are written to ``--output-dir``.
Extract the encoder for downstream use with ``scripts/export_encoder.py``.

Example
-------
    python scripts/pretrain.py --config configs/iron_v1.yaml \
        --data-dir /path/to/hdf5_store \
        --train-csv data/train.csv --val-csv data/val.csv \
        --output-dir runs/iron_v1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deepcbc.pretrain import PretrainConfig, pretrain


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML configuration, e.g. configs/iron_v1.yaml")
    p.add_argument("--data-dir", required=True, help="Root of the HDF5 sample store")
    p.add_argument("--train-csv", required=True)
    p.add_argument("--val-csv", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--resume", action="store_true", help="Continue from <output-dir>/checkpoint_latest.pt")
    p.add_argument("--wandb-project", default=None, help="Log to Weights & Biases (pip install wandb)")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--max-epochs", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--dataset-frac", type=float, help="Subsample each split (for quick trials)")
    p.add_argument("--no-compile", action="store_true", help="Disable torch.compile")
    args = p.parse_args()

    cfg = PretrainConfig.from_yaml(args.config).override(
        batch_size=args.batch_size, max_steps=args.max_steps, max_epochs=args.max_epochs,
        num_workers=args.num_workers, dataset_frac=args.dataset_frac,
        compile=False if args.no_compile else None,
    )
    best = pretrain(cfg, args.data_dir, args.train_csv, args.val_csv, args.output_dir,
                    resume=args.resume, wandb_project=args.wandb_project)
    print(f"Best checkpoint: {best}")


if __name__ == "__main__":
    main()
