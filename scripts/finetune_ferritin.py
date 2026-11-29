#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""Fine-tune the DeepCBC encoder to detect iron deficiency (ferritin < 15 ug/L).

A linear classification head is attached to the latent mean (mu) of the
pretrained encoder and trained in two stages:

  1. head only      -- encoder frozen, for ``--head-only-epochs`` epochs
                       (learning rate ``--head-lr``);
  2. joint          -- all layers fine-tuned together (learning rate ``--lr``,
                       decayed exponentially to ``--min-lr`` over
                       ``--lr-decay-epochs`` epochs).

``--freeze-cnns`` keeps the per-channel CNN feature extractors frozen in
stage 2, so only the encoder MLP and the head are updated.

Iron deficiency is the minority class, so samples below the ferritin threshold
are oversampled ``--pos-oversample`` times (default 2.5) relative to the rest
via a weighted sampler. The epoch with the best validation AUROC is kept,
evaluated on the test split, and saved as a checkpoint that
``ferritin_inference.py`` can load. Per-sample validation and test predictions
are written next to it.

Example
-------
    python scripts/finetune_ferritin.py \
        --encoder-checkpoint checkpoints/deepcbc_encoder.pt \
        --data-dir /path/to/hdf5_store \
        --train-csv data/train.csv \
        --val-csv   data/val.csv \
        --test-csv  data/test.csv \
        --output    checkpoints/ferritin_finetuned.pt
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler

from deepcbc import (
    CBCDataset,
    DeepCBCEncoder,
    LinearHead,
    binary_metrics,
    build_ablation_mask,
    build_samples,
    config,
    format_metrics,
    make_loader,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def batch_masks(encoder, batch, channels_to_zero):
    """Per-sample channel availability combined with a fixed channel ablation."""
    m2d, m1d = batch[4].to(DEVICE), batch[5].to(DEVICE)
    abl_2d, abl_1d = build_ablation_mask(m2d.shape[0], channels_to_zero,
                                         encoder.datasets_2d, encoder.datasets_1d, DEVICE)
    return m2d * abl_2d, m1d * abl_1d


def forward_logits(encoder, head, batch, channels_to_zero, amp):
    d2d = [d.to(DEVICE, non_blocking=True) for d in batch[0]]
    d1d = [d.to(DEVICE, non_blocking=True) for d in batch[1]]
    m2d, m1d = batch_masks(encoder, batch, channels_to_zero)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if (amp and DEVICE.type == "cuda") else nullcontext()
    with ctx:
        mu, _ = encoder(d2d, d1d, m2d, m1d)
        return head(mu).float()


def set_stage(encoder, head, stage, freeze_cnns):
    """Set requires_grad and train/eval mode for stage 1 (head) or 2 (joint)."""
    for p in encoder.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = True
    encoder.eval()
    head.train()
    if stage == 2:
        trainable = [encoder.encoder] if freeze_cnns else [encoder]
        for module in trainable:
            for p in module.parameters():
                p.requires_grad = True
            module.train()


@torch.no_grad()
def predict(encoder, head, loader, channels_to_zero, thr, amp):
    """Per-sample predictions, in the order of the loader's (unshuffled) sample table."""
    encoder.eval()
    head.eval()
    probs, ferr, sids = [], [], []
    for batch in loader:
        probs.append(torch.sigmoid(forward_logits(encoder, head, batch, channels_to_zero, amp)).cpu().numpy())
        ferr.append(batch[2][:, 0].numpy())
        sids.extend(batch[3])
    probs, ferr = np.concatenate(probs), np.concatenate(ferr)
    return pd.DataFrame({
        "Sample No.": sids,
        "analyser_datetime": loader.dataset.samples["analyser_datetime"].to_numpy(),
        "Predicted Class": (probs >= 0.5).astype(int),
        "True Class": (ferr < thr).astype(int),
        "Prediction Probability": probs,
        "FERR": ferr,
    })


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder-checkpoint", required=True, help="Pretrained encoder checkpoint (.pt)")
    p.add_argument("--data-dir", required=True, help="Root of the HDF5 sample store")
    p.add_argument("--train-csv", required=True)
    p.add_argument("--val-csv", required=True)
    p.add_argument("--test-csv", required=True)
    p.add_argument("--output", default="checkpoints/ferritin_finetuned.pt")
    p.add_argument("--ferr-threshold", type=float, default=15.0)
    p.add_argument("--pos-oversample", type=float, default=2.5,
                   help="How many times more often a sample below the threshold is drawn")
    p.add_argument("--channels-to-zero", nargs="*", default=[],
                   help="Channel-name prefixes to mask out, e.g. ret pltf")
    p.add_argument("--epochs", type=int, default=30, help="Maximum number of epochs (both stages)")
    p.add_argument("--patience", type=int, default=10, help="Early-stopping patience on val AUROC")
    p.add_argument("--head-only-epochs", type=int, default=1)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--lr", type=float, default=7e-6, help="Stage-2 learning rate")
    p.add_argument("--min-lr", type=float, default=2e-6)
    p.add_argument("--lr-decay-epochs", type=int, default=20)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--freeze-cnns", action="store_true",
                   help="Keep the CNN feature extractors frozen in stage 2")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--amp", action="store_true",
                   help="bfloat16 autocast on CUDA for training and per-epoch validation")
    p.add_argument("--dataset-frac", type=float, default=1.0,
                   help="Subsample each split (for quick trials)")
    p.add_argument("--seed", type=int, default=config.SEED)
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    thr = args.ferr_threshold
    print(f"Fine-tuning DeepCBC for ferritin < {thr:g} | device {DEVICE} | "
          f"channels masked: {args.channels_to_zero or 'none'}")

    # --- model ---
    encoder, _ = DeepCBCEncoder.from_checkpoint(args.encoder_checkpoint, map_location=DEVICE)
    head = LinearHead(encoder.latent_dim).to(DEVICE)
    print(f"encoder: latent dimension {encoder.latent_dim}")

    # --- data ---
    channels = {"datasets_2d": encoder.datasets_2d, "datasets_1d": encoder.datasets_1d,
                "grid_size_2d": encoder.grid_size_2d}
    splits = {}
    for name, csv in [("train", args.train_csv), ("val", args.val_csv), ("test", args.test_csv)]:
        splits[name] = build_samples(csv, args.data_dir, ["FERR"], require="all",
                                     dataset_frac=args.dataset_frac, seed=args.seed,
                                     channels=encoder.usable_channels(args.channels_to_zero))
        y = splits[name]["FERR"].to_numpy() < thr
        if name != "test" and (y.all() or not y.any()):
            sys.exit(f"The {name} split needs samples both below and above ferritin {thr:g} "
                     f"(found {y.sum()} below, {(~y).sum()} above)")
        if name == "test" and len(y) == 0:
            sys.exit("The test split has no samples with an HDF5 file and FERR")
    if args.batch_size < 2:
        sys.exit("--batch-size must be at least 2 (batch normalisation needs two samples)")
    if len(splits["train"]) < args.batch_size:
        sys.exit(f"Only {len(splits['train'])} training samples; need at least --batch-size ({args.batch_size})")
    y_train = (splits["train"]["FERR"].to_numpy() < thr).astype(int)
    print(f"train: n={len(y_train)}  below threshold={y_train.sum()} ({y_train.mean() * 100:.1f}%), "
          f"oversampled {args.pos_oversample}x")
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(np.where(y_train == 1, args.pos_oversample, 1.0), dtype=torch.double),
        num_samples=len(y_train), replacement=True,
    )
    train_loader = make_loader(CBCDataset(args.data_dir, splits["train"], ["FERR"], is_train=True, use_aug=True, **channels),
                               args.batch_size, num_workers=args.num_workers, sampler=sampler,
                               drop_last=True)  # a batch of one would break batch normalisation
    val_loader = make_loader(CBCDataset(args.data_dir, splits["val"], ["FERR"], **channels),
                             args.batch_size, num_workers=args.num_workers)
    test_loader = make_loader(CBCDataset(args.data_dir, splits["test"], ["FERR"], **channels),
                              args.batch_size, num_workers=args.num_workers)

    criterion = nn.BCEWithLogitsLoss()
    decay = (args.min_lr / args.lr) ** (1.0 / max(args.lr_decay_epochs, 1))
    best = {"auroc": -1.0}
    wait, optimizer, stage = 0, None, 0

    for epoch in range(args.epochs):
        new_stage = 1 if epoch < args.head_only_epochs else 2
        if new_stage != stage:
            stage = new_stage
            set_stage(encoder, head, stage, args.freeze_cnns)
            params = [q for q in list(encoder.parameters()) + list(head.parameters()) if q.requires_grad]
            lr0 = args.head_lr if stage == 1 else args.lr
            optimizer = torch.optim.AdamW(params, lr=lr0, weight_decay=args.weight_decay)
            stage_start = epoch
            n_train = sum(q.numel() for q in params)
            print(f"stage {stage}: {'head only' if stage == 1 else 'joint'} | "
                  f"{n_train:,} trainable parameters | lr {lr0:g}")
        else:
            set_stage(encoder, head, stage, args.freeze_cnns)
        if stage == 2:
            lr = max(args.lr * decay ** (epoch - stage_start), args.min_lr)
            for g in optimizer.param_groups:
                g["lr"] = lr

        running, nb = 0.0, 0
        for batch in train_loader:
            y = (batch[2][:, 0] < thr).float().to(DEVICE)
            loss = criterion(forward_logits(encoder, head, batch, args.channels_to_zero, args.amp), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += loss.item()
            nb += 1

        val_df = predict(encoder, head, val_loader, args.channels_to_zero, thr, args.amp)
        m = binary_metrics(val_df["True Class"], val_df["Prediction Probability"])
        print(f"epoch {epoch + 1:3d}/{args.epochs} | stage {stage} | lr {optimizer.param_groups[0]['lr']:.2e} | "
              f"loss {running / max(nb, 1):.4f} | val AUROC {m['auroc']:.4f}  bal_acc {m['balanced_accuracy']:.4f}")

        if m["auroc"] > best["auroc"]:
            best = {"auroc": m["auroc"], "epoch": epoch + 1,
                    "encoder": copy.deepcopy(encoder.state_dict()),
                    "head": copy.deepcopy(head.state_dict())}
            wait = 0
        elif stage == 2:
            wait += 1
            if wait >= args.patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    # --- restore best epoch, evaluate, save ---
    if "encoder" not in best:
        sys.exit("Validation AUROC was never finite; check the validation split")
    encoder.load_state_dict(best["encoder"])
    head.load_state_dict(best["head"])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    results = {}
    for name, loader in [("val", val_loader), ("test", test_loader)]:
        # final predictions in float32, so they match ferritin_inference.py exactly
        df = predict(encoder, head, loader, args.channels_to_zero, thr, amp=False)
        df.to_csv(out.with_name(f"{out.stem}_{name}_predictions.csv"), index=False)
        results[name] = binary_metrics(df["True Class"], df["Prediction Probability"])
    print(f"\nBest epoch {best['epoch']} (val AUROC {best['auroc']:.4f}); test split:")
    print(format_metrics(results["test"]))

    torch.save(
        {
            "model_state_dict": best["encoder"],
            "head_state_dict": best["head"],
            "config": encoder.config_dict(),
            "latent_dim": encoder.latent_dim,
            "datasets_2d": encoder.datasets_2d,
            "datasets_1d": encoder.datasets_1d,
            "ferr_threshold": thr,
            "channels_to_zero": list(args.channels_to_zero),
            "best_epoch": best["epoch"],
            "args": {k: v for k, v in vars(args).items()},
            "metrics": results,
        },
        out,
    )
    with open(out.with_suffix(".json"), "w") as f:
        json.dump({"best_epoch": best["epoch"], "args": vars(args), "metrics": results}, f, indent=2)
    print(f"\nSaved fine-tuned checkpoint to {out} (+ predictions and metrics alongside)")


if __name__ == "__main__":
    main()
