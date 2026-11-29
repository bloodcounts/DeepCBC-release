#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""Run iron-deficiency inference with a fine-tuned DeepCBC model.

Loads a checkpoint written by ``finetune_ferritin.py``, predicts on a cohort,
and writes per-sample probabilities to CSV (columns ``Sample No.``,
``analyser_datetime``, ``Channels Used``, ``Predicted Class``, ``Prediction
Probability`` and, when ferritin is available, ``True Class`` and ``FERR``).
Samples whose file cannot be read, or that have no usable input channel, get
no prediction. With ``--has-labels`` the classification metrics are printed and
written to a JSON file next to the CSV.

Example
-------
    python scripts/ferritin_inference.py \
        --checkpoint checkpoints/ferritin_finetuned.pt \
        --data-dir /path/to/hdf5_store \
        --csv data/test.csv \
        --output results/test_predictions.csv \
        --has-labels
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch

from deepcbc import (
    CBCDataset,
    DeepCBCEncoder,
    LinearHead,
    binary_metrics,
    build_ablation_mask,
    build_samples,
    format_metrics,
    make_loader,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_finetuned(checkpoint_path):
    encoder, ckpt = DeepCBCEncoder.from_checkpoint(checkpoint_path, map_location=DEVICE)
    encoder.freeze()
    head = LinearHead(encoder.latent_dim).to(DEVICE)
    head.load_state_dict(ckpt["head_state_dict"])
    head.eval()
    return encoder, head, ckpt


@torch.no_grad()
def run(encoder, head, loader, channels_to_zero):
    probs, sids, ferr, n_channels = [], [], [], []
    for batch in loader:
        d2d = [d.to(DEVICE) for d in batch[0]]
        d1d = [d.to(DEVICE) for d in batch[1]]
        abl2d, abl1d = build_ablation_mask(batch[4].shape[0], channels_to_zero,
                                           encoder.datasets_2d, encoder.datasets_1d, DEVICE)
        m2d, m1d = batch[4].to(DEVICE) * abl2d, batch[5].to(DEVICE) * abl1d
        mu, _ = encoder(d2d, d1d, m2d, m1d)
        probs.append(torch.sigmoid(head(mu)).float().cpu().numpy())
        n_channels.append((m2d.sum(1) + m1d.sum(1)).cpu().numpy())
        sids.extend(batch[3])
        ferr.append(batch[2][:, 0].numpy() if batch[2].shape[1] > 0
                    else np.full(len(batch[3]), np.nan, dtype=np.float32))
    return np.concatenate(probs), np.array(sids), np.concatenate(ferr), np.concatenate(n_channels)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="Checkpoint written by finetune_ferritin.py")
    p.add_argument("--data-dir", required=True, help="Root of the HDF5 sample store")
    p.add_argument("--csv", required=True, help="Cohort CSV (Sample No., Date, Time [, FERR])")
    p.add_argument("--output", default="ferritin_predictions.csv")
    p.add_argument("--has-labels", action="store_true",
                   help="The CSV has FERR: keep only labelled samples and report metrics")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--dataset-frac", type=float, default=1.0,
                   help="Subsample the cohort (for quick trials)")
    args = p.parse_args()

    encoder, head, ckpt = load_finetuned(args.checkpoint)
    thr = ckpt["ferr_threshold"]
    channels_to_zero = ckpt.get("channels_to_zero", [])
    print(f"Loaded fine-tuned model | ferritin < {thr:g} | "
          f"channels masked: {channels_to_zero or 'none'} | device {DEVICE}")

    target_cols = ["FERR"] if args.has_labels else []
    samples = build_samples(args.csv, args.data_dir, target_cols,
                            require="all" if args.has_labels else "none",
                            dataset_frac=args.dataset_frac)
    if samples.empty:
        sys.exit("No samples with an HDF5 file found for this CSV")
    carry = ["FERR"] if "FERR" in samples.columns else []
    loader = make_loader(CBCDataset(args.data_dir, samples, carry, datasets_2d=encoder.datasets_2d,
                                    datasets_1d=encoder.datasets_1d, grid_size_2d=encoder.grid_size_2d),
                         args.batch_size, num_workers=args.num_workers)

    probs, sids, ferr, n_channels = run(encoder, head, loader, channels_to_zero)
    empty = (n_channels == 0) | ~np.isfinite(probs)  # no usable input channel: no prediction
    if empty.any():
        print(f"Warning: {empty.sum()} samples have no usable input channel; their prediction is left empty")
        probs = np.where(empty, np.nan, probs)
    df = pd.DataFrame({"Sample No.": sids,
                       "analyser_datetime": samples["analyser_datetime"].to_numpy(),
                       "Channels Used": n_channels.astype(int),
                       "Predicted Class": pd.Series((probs >= 0.5).astype(int)).where(~empty).astype("Int64"),
                       "Prediction Probability": probs})
    labelled = np.isfinite(ferr)
    if labelled.any():
        df["True Class"] = pd.Series((ferr < thr).astype(int)).where(labelled).astype("Int64")
        df["FERR"] = ferr

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} predictions to {out}")

    scored = labelled & ~empty
    if args.has_labels and scored.any():
        m = binary_metrics((ferr[scored] < thr).astype(int), probs[scored])
        print("\nMetrics:\n" + format_metrics(m))
        with open(out.with_suffix(".metrics.json"), "w") as f:
            json.dump(m, f, indent=2)


if __name__ == "__main__":
    main()
