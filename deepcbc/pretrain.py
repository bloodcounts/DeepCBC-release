# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""Self-supervised pretraining of the full DeepCBC model.

The training recipe is defined by a :class:`PretrainConfig`, usually read from
a YAML file in ``configs/``. One optimiser step per batch; per epoch the model
is evaluated on the validation split, ``checkpoint_latest.pt`` is written and
``checkpoint_best.pt`` is updated when the validation loss improves.

Schedules (both computed per optimiser step):

* learning rate: linear warm-up from 0 over ``warmup_epochs``, then exponential
  decay from ``lr`` to ``min_lr`` over ``lr_decay_epochs``, then constant;
* KL weight: linear increase from 0 to ``kl_weight`` over ``kl_anneal_epochs``.

``checkpoint_best.pt`` is selected on the validation ``total_loss``, which is
computed with the KL weight at the start of that epoch (so during the KL
warm-up, later epochs are scored with a larger KL weight). ``resume=True``
continues after the last evaluated epoch in ``checkpoint_latest.pt``; the order
of the training batches after a resume differs from an uninterrupted run.
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from . import config as C
from .data import CBCDataset, build_samples, make_loader
from .losses import vae_loss
from .vae import DeepCBCVAE


@dataclass
class PretrainConfig:
    # model
    datasets_2d: List[str] = field(default_factory=lambda: list(C.DATASETS_2D))
    datasets_1d: List[str] = field(default_factory=lambda: list(C.DATASETS_1D))
    latent_dim: int = C.LATENT_DIM
    encoder_hidden_dim: int = C.ENCODER_HIDDEN_DIM
    encoder_num_layers: int = C.ENCODER_NUM_LAYERS
    grid_size_2d: int = C.GRID_SIZE_2D
    pretrained_backbones: bool = True
    channel_dropout: float = 0.25
    # loss
    recon_weight: float = 300.0
    kl_weight: float = 4.5
    kl_anneal_epochs: float = 10
    # optimiser and learning-rate schedule
    lr: float = 1e-4
    min_lr: float = 4e-5
    warmup_epochs: float = 1
    lr_decay_epochs: float = 600
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    # run
    batch_size: int = 128
    max_epochs: int = 10_000
    max_steps: Optional[int] = None
    eval_every: int = 1
    bf16: bool = True
    compile: bool = True
    seed: int = C.SEED
    # data
    require_columns: List[str] = field(default_factory=lambda: ["HGB(g/dL)"])
    augment_1d: bool = True
    dataset_frac: float = 1.0
    num_workers: int = 12

    @classmethod
    def from_yaml(cls, path) -> "PretrainConfig":
        import yaml

        raw = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(raw) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        return cls(**raw)

    def override(self, **kwargs) -> "PretrainConfig":
        return dataclasses.replace(self, **{k: v for k, v in kwargs.items() if v is not None})


def lr_factor(step: int, steps_per_epoch: int, cfg: PretrainConfig) -> float:
    """Multiplier of ``cfg.lr`` at optimiser step ``step``."""
    epoch = step / steps_per_epoch
    if epoch < cfg.warmup_epochs:
        return epoch / cfg.warmup_epochs
    decayed = epoch - cfg.warmup_epochs
    floor = cfg.min_lr / cfg.lr
    if decayed > cfg.lr_decay_epochs:
        return floor
    return floor ** (decayed / cfg.lr_decay_epochs)


def kl_factor(step: float, steps_per_epoch: int, cfg: PretrainConfig) -> float:
    """KL weight after ``step`` optimiser steps (linear annealing over ``kl_anneal_epochs``)."""
    if cfg.kl_anneal_epochs <= 0:
        return cfg.kl_weight
    return min(1.0, step / (cfg.kl_anneal_epochs * steps_per_epoch)) * cfg.kl_weight


def _seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _to(batch, device):
    d2d = [d.to(device, non_blocking=True) for d in batch[0]]
    d1d = [d.to(device, non_blocking=True) for d in batch[1]]
    return d2d, d1d, batch[4].to(device), batch[5].to(device)


def _step_losses(model, raw, batch, device, cfg, kl_w, amp_ctx):
    d2d, d1d, m2d, m1d = _to(batch, device)
    with amp_ctx():
        r2d, r1d, mu, logvar = model(d2d, d1d, m2d, m1d)
        return vae_loss(r2d, r1d, d2d, d1d, mu.float(), logvar.float(), raw.datasets_2d, raw.datasets_1d,
                        kl_weight=kl_w, recon_weight=cfg.recon_weight, mask_2d=m2d, mask_1d=m1d)


@torch.no_grad()
def evaluate(model, raw, loader, device, cfg, kl_w, amp_ctx) -> dict:
    """Sample-weighted mean of every loss term over a loader."""
    model.eval()
    sums, n = {}, 0
    for batch in loader:
        losses = _step_losses(model, raw, batch, device, cfg, kl_w, amp_ctx)
        bs = batch[4].shape[0]
        for k, v in losses.items():
            sums[k] = sums.get(k, 0.0) + float(v) * bs
        n += bs
    return {k: v / max(n, 1) for k, v in sums.items()}


def _save(path: Path, raw, optimizer, scheduler, epoch, step, metrics, best, cfg):
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model_state_dict": raw.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch, "global_step": step,
        "metrics": metrics, "best_metric": best,
        "config": raw.config_dict(),
        "train_config": dataclasses.asdict(cfg),
    }, tmp)
    tmp.replace(path)


def pretrain(cfg: PretrainConfig, data_dir: str, train_csv: str, val_csv: str, output_dir: str,
             resume: bool = False, wandb_project: Optional[str] = None) -> Path:
    """Run pretraining; returns the path of the best checkpoint."""
    _seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # --- data: samples with an HDF5 file and the required columns present ---
    channels = dict(datasets_2d=cfg.datasets_2d, datasets_1d=cfg.datasets_1d, grid_size_2d=cfg.grid_size_2d)
    splits = {name: build_samples(csv, data_dir, cfg.require_columns, require="all",
                                  dataset_frac=cfg.dataset_frac, seed=cfg.seed)
              for name, csv in [("train", train_csv), ("val", val_csv)]}
    train_loader = make_loader(CBCDataset(data_dir, splits["train"], is_train=True, use_aug=cfg.augment_1d, **channels),
                               cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, drop_last=True)
    val_loader = make_loader(CBCDataset(data_dir, splits["val"], **channels),
                             cfg.batch_size, num_workers=cfg.num_workers, drop_last=True)
    steps_per_epoch = len(train_loader)
    if steps_per_epoch == 0 or len(val_loader) == 0:
        raise ValueError("Not enough samples for one batch; lower batch_size")

    # --- model, optimiser, schedules ---
    raw = DeepCBCVAE(datasets_2d=cfg.datasets_2d, datasets_1d=cfg.datasets_1d, latent_dim=cfg.latent_dim,
                     encoder_hidden_dim=cfg.encoder_hidden_dim, encoder_num_layers=cfg.encoder_num_layers,
                     grid_size_2d=cfg.grid_size_2d, channel_dropout=cfg.channel_dropout,
                     pretrained_backbones=cfg.pretrained_backbones).to(device)
    model = torch.compile(raw) if (cfg.compile and device.type == "cuda") else raw
    optimizer = torch.optim.AdamW(raw.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, steps_per_epoch, cfg))
    use_bf16 = cfg.bf16 and device.type == "cuda"

    def amp_ctx():
        return torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    start_epoch, step, best = 0, 0, math.inf
    history_path = out / "metrics_history.json"
    history = json.loads(history_path.read_text()) if (resume and history_path.exists()) else []
    if resume and (out / "checkpoint_latest.pt").exists():
        ckpt = torch.load(out / "checkpoint_latest.pt", map_location=device, weights_only=True)
        raw.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch, step, best = ckpt["epoch"] + 1, ckpt["global_step"], ckpt["best_metric"]
        print(f"Resumed from epoch {ckpt['epoch']} (step {step})")

    run = None
    if wandb_project:
        import wandb
        run = wandb.init(project=wandb_project, config=dataclasses.asdict(cfg), dir=str(out))

    n_params = sum(p.numel() for p in raw.parameters())
    print(f"DeepCBC pretraining | {n_params / 1e6:.1f}M parameters | device {device} | "
          f"train {len(splits['train'])} / val {len(splits['val'])} samples | {steps_per_epoch} steps per epoch")

    def reached_max_steps() -> bool:
        return cfg.max_steps is not None and step >= cfg.max_steps

    if reached_max_steps():
        print(f"Already at max_steps ({step}); nothing to do")
    for epoch in range(start_epoch, cfg.max_epochs):
        if reached_max_steps():
            break
        model.train()
        t0, sums, n = time.time(), {}, 0
        for batch_idx, batch in enumerate(train_loader):
            if reached_max_steps():
                break
            kl_w = kl_factor(step, steps_per_epoch, cfg)
            losses = _step_losses(model, raw, batch, device, cfg, kl_w, amp_ctx)
            loss = losses["total_loss"]
            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                print(f"Non-finite loss at epoch {epoch}, batch {batch_idx}; batch skipped")
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw.parameters(), max_norm=cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            step += 1
            bs = batch[4].shape[0]
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v) * bs
            n += bs
            if run is not None and step % 50 == 0:
                run.log({**{f"train/{k}": float(v) for k, v in losses.items()},
                         "lr": optimizer.param_groups[0]["lr"], "kl_weight": kl_w}, step=step)
        train_metrics = {k: v / max(n, 1) for k, v in sums.items()}

        last = reached_max_steps() or epoch == cfg.max_epochs - 1
        if (epoch + 1) % cfg.eval_every == 0 or last:
            # validation uses the KL weight at the start of the epoch
            val = evaluate(model, raw, val_loader, device, cfg, kl_factor(epoch * steps_per_epoch,
                                                                          steps_per_epoch, cfg), amp_ctx)
            improved = val["total_loss"] < best
            best = min(best, val["total_loss"])
            _save(out / "checkpoint_latest.pt", raw, optimizer, scheduler, epoch, step, val, best, cfg)
            if improved:
                _save(out / "checkpoint_best.pt", raw, optimizer, scheduler, epoch, step, val, best, cfg)
            history.append({"epoch": epoch, "global_step": step, "train": train_metrics, "val": val})
            history_path.write_text(json.dumps(history, indent=1))
            if run is not None:
                run.log({f"val/{k}": v for k, v in val.items()}, step=step)
            print(f"epoch {epoch:4d} | step {step:7d} | {time.time() - t0:6.0f}s | "
                  f"train {train_metrics.get('total_loss', float('nan')):.2f} | val {val['total_loss']:.2f} | "
                  f"recon {val['recon_loss_total']:.4f} | KL {val['kl_loss']:.4f}{' *' if improved else ''}")
        if last:
            break

    if run is not None:
        run.finish()
    return out / "checkpoint_best.pt"
