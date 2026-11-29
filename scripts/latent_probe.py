#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""Probe the frozen DeepCBC latent representation for donor attributes.

The encoder is frozen and used purely for dimensionality reduction: for each
sample we take the latent mean (mu), standardise it on the training split, and
fit a probe on the training split that is evaluated on validation and test.

Tasks (``--tasks``; column in the CSV in brackets):

  * sex     -- classification  [subject_gender]
  * rh      -- RhD positive vs negative, classification  [rh_positive]
  * abo_o   -- ABO group O vs A/B/AB, classification  [blood_type_o]
  * age     -- regression  [FBC_subject_age]

Probes (``--probe``): ``linear`` (class-balanced logistic regression / ridge
regression) or ``mlp`` (two hidden layers, 512 and 128 units). Classification
reports AUROC and balanced accuracy, regression R2 and MAE. Each task uses
only the samples where its target is present.

Example
-------
    python scripts/latent_probe.py \
        --encoder-checkpoint checkpoints/deepcbc_encoder.pt \
        --data-dir /path/to/hdf5_store \
        --train-csv data/train.csv \
        --val-csv   data/val.csv \
        --test-csv  data/test.csv \
        --output-dir results/latent_probe
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

from deepcbc import CBCDataset, DeepCBCEncoder, build_ablation_mask, build_samples, config, make_loader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# task name -> (CSV column, kind)
TASKS = {
    "sex": ("subject_gender", "classification"),
    "rh": ("rh_positive", "classification"),
    "abo_o": ("blood_type_o", "classification"),
    "age": ("FBC_subject_age", "regression"),
}


@torch.no_grad()
def extract_latents(encoder, loader, channels_to_zero=()):
    """Return (mu [N, D], targets [N, T], sample numbers [N])."""
    encoder.eval()
    mus, tgts, sids = [], [], []
    for batch in loader:
        d2d = [d.to(DEVICE) for d in batch[0]]
        d1d = [d.to(DEVICE) for d in batch[1]]
        abl2d, abl1d = build_ablation_mask(batch[4].shape[0], channels_to_zero,
                                           encoder.datasets_2d, encoder.datasets_1d, DEVICE)
        mu, _ = encoder(d2d, d1d, batch[4].to(DEVICE) * abl2d, batch[5].to(DEVICE) * abl1d)
        mus.append(mu.float().cpu().numpy())
        tgts.append(batch[2].numpy())
        sids.extend(batch[3])
    return np.concatenate(mus), np.concatenate(tgts), np.array(sids)


def make_probe(kind, probe, seed):
    if probe == "linear":
        if kind == "classification":
            return LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
        return Ridge(alpha=1.0)
    mlp = MLPClassifier if kind == "classification" else MLPRegressor
    return mlp(hidden_layer_sizes=(512, 128), early_stopping=True, max_iter=200, random_state=seed)


def run_task(name, kind, probe, X, y, seed):
    """Fit on train, evaluate on every split. X, y: {split: array}. Returns [] if the task cannot be fitted."""
    ok = np.isfinite(y["train"])
    ytr = y["train"][ok]
    if kind == "classification":
        values = set(np.unique(ytr).tolist())
        if not values <= {0.0, 1.0} or len(values) < 2:
            print(f"Skipping {name}: training labels must contain both 0 and 1 (found {sorted(values)})")
            return []
    elif ok.sum() < 2:
        print(f"Skipping {name}: fewer than 2 labelled training samples")
        return []
    model = make_probe(kind, probe, seed)
    try:
        model.fit(X["train"][ok], ytr.astype(int) if kind == "classification" else ytr)
    except ValueError as exc:  # e.g. too few samples for the MLP's internal validation split
        print(f"Skipping {name}: could not fit the {probe} probe ({exc})")
        return []
    rows = []
    for split in X:
        mm = np.isfinite(y[split])
        if kind == "classification":
            mm &= np.isin(y[split], (0.0, 1.0))  # evaluate only valid 0/1 labels
        if mm.sum() == 0:
            continue
        row = {"task": name, "probe": probe, "split": split, "n": int(mm.sum())}
        if kind == "classification":
            yt = y[split][mm].astype(int)
            if len(np.unique(yt)) < 2:
                continue
            prob = model.predict_proba(X[split][mm])[:, 1]
            row.update(auroc=float(roc_auc_score(yt, prob)),
                       balanced_accuracy=float(balanced_accuracy_score(yt, (prob >= 0.5).astype(int))),
                       n_pos=int(yt.sum()))
        else:
            pred = model.predict(X[split][mm])
            row.update(r2=float(r2_score(y[split][mm], pred)),
                       mae=float(mean_absolute_error(y[split][mm], pred)))
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder-checkpoint", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--train-csv", required=True)
    p.add_argument("--val-csv", required=True)
    p.add_argument("--test-csv", required=True)
    p.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    p.add_argument("--probe", choices=["linear", "mlp"], default="linear")
    p.add_argument("--channels-to-zero", nargs="*", default=None,
                   help="Channel-name prefixes to mask out, e.g. ret pltf "
                        "(default: the masking stored in the checkpoint, if any)")
    p.add_argument("--output-dir", default="results/latent_probe")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--dataset-frac", type=float, default=1.0,
                   help="Subsample each split (for quick trials)")
    p.add_argument("--save-latents", action="store_true", help="Also write the latents to .npz")
    p.add_argument("--seed", type=int, default=config.SEED)
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    columns = [TASKS[t][0] for t in args.tasks]
    print(f"Latent probes ({args.probe}): {', '.join(args.tasks)} | device {DEVICE}")

    encoder, ckpt = DeepCBCEncoder.from_checkpoint(args.encoder_checkpoint, map_location=DEVICE)
    encoder.freeze()
    if args.channels_to_zero is None:  # default: the masking the checkpoint was fine-tuned with
        args.channels_to_zero = list(ckpt.get("channels_to_zero", [])) if isinstance(ckpt, dict) else []
    print(f"encoder: latent dimension {encoder.latent_dim} | channels masked: {args.channels_to_zero or 'none'}")

    data = {}
    for split, csv in [("train", args.train_csv), ("val", args.val_csv), ("test", args.test_csv)]:
        samples = build_samples(csv, args.data_dir, columns, require="any",
                                dataset_frac=args.dataset_frac, seed=args.seed,
                                channels=encoder.usable_channels(args.channels_to_zero))
        if samples.empty:
            sys.exit(f"The {split} split has no samples with an HDF5 file and any of {columns}")
        loader = make_loader(CBCDataset(args.data_dir, samples, columns, datasets_2d=encoder.datasets_2d,
                                        datasets_1d=encoder.datasets_1d, grid_size_2d=encoder.grid_size_2d),
                             args.batch_size, num_workers=args.num_workers)
        mu, tgt, sids = extract_latents(encoder, loader, args.channels_to_zero)
        data[split] = {"mu": mu, "tgt": tgt, "sids": sids,
                       "datetimes": samples["analyser_datetime"].to_numpy().astype(str)}
        print(f"[{split}] latents {mu.shape}")

    scaler = StandardScaler().fit(data["train"]["mu"])
    X = {s: scaler.transform(d["mu"]) for s, d in data.items()}

    results = []
    for i, task in enumerate(args.tasks):
        kind = TASKS[task][1]
        y = {s: d["tgt"][:, i] for s, d in data.items()}
        results += run_task(task, kind, args.probe, X, y, args.seed)

    print("\nResults")
    for r in results:
        if "auroc" in r:
            print(f"  {r['task']:<6} [{r['split']:>5}]  AUROC={r['auroc']:.3f}  "
                  f"bal_acc={r['balanced_accuracy']:.3f}  n={r['n']} (pos={r['n_pos']})")
        else:
            print(f"  {r['task']:<6} [{r['split']:>5}]  R2={r['r2']:.3f}  MAE={r['mae']:.2f}  n={r['n']}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"latent_probe_{args.probe}.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved metrics to {out / f'latent_probe_{args.probe}.json'}")
    if args.save_latents:
        for s, d in data.items():
            np.savez_compressed(out / f"latents_{s}.npz", mu=d["mu"], targets=d["tgt"],
                                sample_no=d["sids"], analyser_datetime=d["datetimes"],
                                target_columns=np.array(columns))
        print(f"Saved latents to {out}/latents_*.npz")


if __name__ == "__main__":
    main()
