"""Training, validation, and N-slice inference runner for MARIO Task 1."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from monai.data import DataLoader
from monai.transforms import Activations, AsDiscrete, Compose
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from ..common.grad_scaler import NativeScalerWithGradNormCount
from ..common.metrics import compute_task_metrics


class Task1Runner:
    """Handles training, validation, and N-slice inference for Task 1 models."""

    def __init__(
        self,
        model: torch.nn.Module,
        cfg: dict[str, Any],
        device: torch.device,
        output_dir: str | Path | None = None,
        ddp: bool = False,
        local_rank: int = 0,
    ) -> None:
        self.cfg = cfg
        self.ddp = ddp
        self.local_rank = local_rank
        self.device = torch.device(f"cuda:{local_rank}") if ddp else device

        self.model = model.to(self.device)
        if ddp:
            self.model = DDP(self.model, device_ids=[local_rank])

        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.post_trans = Compose([Activations(softmax=True, dim=1), AsDiscrete(argmax=True, dim=1)])

    def load_checkpoint(self, checkpoint_path: str | Path, strict: bool = True) -> dict[str, Any]:
        """Load model weights from a saved snapshot dictionary."""
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        snapshot = torch.load(checkpoint_path, map_location="cpu")
        state_dict = snapshot["MODEL_STATE"] if "MODEL_STATE" in snapshot else snapshot
        target = self.model.module if self.ddp else self.model
        target.load_state_dict(state_dict, strict=strict)
        return snapshot

    @torch.inference_mode()
    def _n_slice_forward(self, x_0: torch.Tensor, x_1: torch.Tensor, n_slices: int) -> torch.Tensor:
        """Divide paired volumes into consecutive windows of length ``n_slices`` and run inference.

        If ``vol_len`` is not divisible by ``n_slices``, the remaining trailing B-scans are
        processed together in a final window (matching Section 2.1 of the paper).
        """
        vol_len = x_0.shape[1]
        if vol_len != x_1.shape[1]:
            raise ValueError(f"Paired volumes have mismatched lengths: {vol_len} vs {x_1.shape[1]}")

        if n_slices <= 0 or vol_len <= n_slices:
            return self.model(x_0, x_1)

        n_full = vol_len // n_slices
        remainder = vol_len % n_slices

        if remainder > 0:
            x_0_chunks = x_0[:, :-remainder].reshape(n_full, n_slices, *x_0.shape[2:])
            x_1_chunks = x_1[:, :-remainder].reshape(n_full, n_slices, *x_1.shape[2:])
            x_0_rem = x_0[:, -remainder:]
            x_1_rem = x_1[:, -remainder:]
            out = self.model(x_0_chunks, x_1_chunks)
            out_rem = self.model(x_0_rem, x_1_rem)
            return torch.cat([out, out_rem], dim=0)

        x_0_chunks = x_0.reshape(n_full, n_slices, *x_0.shape[2:])
        x_1_chunks = x_1.reshape(n_full, n_slices, *x_1.shape[2:])
        return self.model(x_0_chunks, x_1_chunks)

    @torch.inference_mode()
    def predict(
        self,
        inf_loader: DataLoader,
        n_slice_inference: bool = True,
        n_slices: int = 5,
    ) -> pd.DataFrame:
        """Run inference over all paired volumes and return case-level predictions DataFrame."""
        self.model.eval()
        cases: list[int] = []
        preds: list[int] = []

        for batch in tqdm(inf_loader, desc="Task 1 Inference", unit="vol"):
            x_0 = batch["oct_t0"].as_tensor().to(self.device, non_blocking=True)
            x_1 = batch["oct_t1"].as_tensor().to(self.device, non_blocking=True)

            if n_slice_inference:
                logits = self._n_slice_forward(x_0, x_1, n_slices=n_slices)
            else:
                logits = self.model(x_0, x_1)

            if torch.isnan(logits).any():
                raise RuntimeError("NaN detected in Task 1 model output during inference.")

            batch_preds = self.post_trans(logits).detach().cpu().to(torch.int64).reshape(-1).tolist()
            batch_cases = [int(c.item()) if torch.is_tensor(c) else int(c) for c in batch["case"]]

            if len(batch_cases) != len(batch_preds):
                raise RuntimeError(
                    f"Case count ({len(batch_cases)}) != prediction count ({len(batch_preds)})."
                )
            cases.extend(batch_cases)
            preds.extend(batch_preds)

        predictions_df = pd.DataFrame({"case": cases, "prediction": preds})
        predictions_df = predictions_df.sort_values(by="case").reset_index(drop=True)
        return predictions_df

    def _build_loss_fn(self, train_cfg: dict[str, Any]) -> torch.nn.Module:
        loss_name = train_cfg.get("loss_fn", "ce").lower()
        class_weights = train_cfg.get("class_weights")
        if loss_name == "ce":
            weight = (
                torch.tensor(class_weights, dtype=torch.float32, device=self.device)
                if class_weights is not None
                else None
            )
            return torch.nn.CrossEntropyLoss(weight=weight).to(self.device)
        if loss_name == "focal":
            alpha = class_weights if class_weights is not None else [1.0, 0.2, 1.0, 1.5]
            return torch.hub.load(
                "adeelh/pytorch-multi-class-focal-loss",
                model="focal_loss",
                alpha=alpha,
                gamma=train_cfg.get("focal_gamma", 4.0),
                reduction="mean",
                device=self.device,
                dtype=torch.float32,
                force_reload=False,
            )
        raise ValueError(f"Unsupported loss_fn: {loss_name}")

    def _build_optimizer_and_scheduler(
        self, train_cfg: dict[str, Any], steps_per_epoch: int
    ) -> tuple[torch.optim.Optimizer, Any]:
        opt_name = train_cfg.get("optimizer", "AdamW")
        lr = float(train_cfg.get("lr", 1e-4))
        weight_decay = float(train_cfg.get("weight_decay", 0.05))

        if opt_name.lower() in ("adam", "adamw"):
            optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95)
            )
        elif opt_name.lower() == "sgd":
            optimizer = torch.optim.SGD(
                self.model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unsupported optimizer: {opt_name}")

        n_epochs = int(train_cfg.get("epochs", 100))
        lr_policy = train_cfg.get("lr_policy", "cosine_warmup")
        if lr_policy == "cosine_warmup":
            total_steps = max(1, steps_per_epoch * n_epochs)
            warmup_epochs = int(train_cfg.get("warmup_epochs", 10))
            warmup_steps = int(steps_per_epoch * warmup_epochs)
            scheduler = get_cosine_schedule_with_warmup(
                optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps, num_cycles=0.5
            )
        elif lr_policy == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
        elif lr_policy == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.05, threshold=0.01, patience=5, min_lr=1e-6
            )
        else:
            raise ValueError(f"Unsupported lr_policy: {lr_policy}")
        return optimizer, scheduler

    def train(self, train_loader: DataLoader, val_loader: DataLoader | None = None) -> dict[str, list]:
        """Run full training and validation loop for Task 1."""
        if self.output_dir is None:
            raise ValueError("output_dir must be set when training.")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        train_cfg = self.cfg.get("training", {})
        data_cfg = self.cfg.get("data", {})

        n_epochs = int(train_cfg.get("epochs", 100))
        val_freq = int(train_cfg.get("val_freq", 1))
        save_every = int(train_cfg.get("save_every", 10))
        use_amp = bool(train_cfg.get("amp", False))
        clip_grad = train_cfg.get("clip_grad", 0.1)
        lr_policy = train_cfg.get("lr_policy", "cosine_warmup")
        n_slice_inference = bool(data_cfg.get("n_slice_inference", True))
        n_slices = int(data_cfg.get("n_slices", 5))
        max_steps = train_cfg.get("max_steps")

        optimizer, scheduler = self._build_optimizer_and_scheduler(train_cfg, len(train_loader))
        loss_fn = self._build_loss_fn(train_cfg)
        scaler = NativeScalerWithGradNormCount(use_amp=use_amp)

        is_main = (not self.ddp) or (self.local_rank == 0)
        writer = SummaryWriter(log_dir=str(self.output_dir / "tensorboard")) if is_main else None
        log_file = self.output_dir / "train_log.txt"

        logs: dict[str, list[float]] = {
            "epoch_loss_values": [],
            "f1_values": [],
            "rk_coeff_values": [],
            "specificity_values": [],
            "mean_metric_values": [],
        }

        best_metric = -1.0
        for epoch in range(n_epochs):
            if self.ddp and hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)

            t0 = time.time()
            self.model.train()
            running_loss = 0.0
            steps = 0

            for batch in tqdm(train_loader, desc=f"Task 1 Epoch {epoch + 1}/{n_epochs}", disable=not is_main):
                x_0 = batch["oct_t0"].as_tensor().to(self.device, non_blocking=True)
                x_1 = batch["oct_t1"].as_tensor().to(self.device, non_blocking=True)
                targets = batch["label"].to(self.device, non_blocking=True).reshape(-1)

                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(dtype=torch.float16, enabled=use_amp and self.device.type == "cuda"):
                    output = self.model(x_0, x_1)
                    loss = loss_fn(output, targets)

                scaler(loss, optimizer, model=self.model, clip_grad=clip_grad)
                running_loss += float(loss.item())
                steps += 1
                if lr_policy == "cosine_warmup":
                    scheduler.step()
                if max_steps is not None and steps >= int(max_steps):
                    break

            epoch_loss = running_loss / max(1, steps)
            logs["epoch_loss_values"].append(epoch_loss)
            if lr_policy == "cosine":
                scheduler.step()

            if is_main:
                msg = (
                    f"[Epoch {epoch + 1}/{n_epochs}] train_loss={epoch_loss:.4f} "
                    f"elapsed={time.time() - t0:.1f}s"
                )
                print(msg)
                with log_file.open("a", encoding="utf-8") as handle:
                    handle.write(msg + "\n")
                if writer is not None:
                    writer.add_scalar("train/loss", epoch_loss, epoch + 1)

            if val_loader is not None and (epoch + 1) % val_freq == 0:
                val_metrics, val_loss = self._validate(
                    val_loader, loss_fn, n_slice_inference=n_slice_inference, n_slices=n_slices, max_steps=max_steps
                )
                if lr_policy == "plateau":
                    scheduler.step(val_loss)
                logs["f1_values"].append(val_metrics["F1_score"])
                logs["rk_coeff_values"].append(val_metrics["Rk-correlation"])
                logs["specificity_values"].append(val_metrics["Specificity"])
                logs["mean_metric_values"].append(val_metrics["Mean_metric"])

                if is_main:
                    mean_m = val_metrics["Mean_metric"]
                    if writer is not None:
                        writer.add_scalar("val/f1", val_metrics["F1_score"], epoch + 1)
                        writer.add_scalar("val/rk_corr", val_metrics["Rk-correlation"], epoch + 1)
                        writer.add_scalar("val/specificity", val_metrics["Specificity"], epoch + 1)
                        writer.add_scalar("val/mean_metric", mean_m, epoch + 1)
                    if mean_m > best_metric:
                        best_metric = mean_m
                        self._save_snapshot(epoch + 1, optimizer, scheduler, logs, "best_valid_model.pt")
                    msg = f"[Epoch {epoch + 1}/{n_epochs}] val_mean={mean_m:.4f} best_mean={best_metric:.4f}"
                    print(msg)
                    with log_file.open("a", encoding="utf-8") as handle:
                        handle.write(msg + "\n")

            if is_main and (epoch + 1) % save_every == 0:
                self._save_snapshot(epoch + 1, optimizer, scheduler, logs, "snapshot.pt")

        if is_main:
            self._save_snapshot(n_epochs, optimizer, scheduler, logs, "latest_model.pt")
            if writer is not None:
                writer.flush()
                writer.close()
        return logs

    @torch.inference_mode()
    def _validate(
        self,
        val_loader: DataLoader,
        loss_fn: torch.nn.Module,
        n_slice_inference: bool,
        n_slices: int,
        max_steps: int | None = None,
    ) -> tuple[dict[str, Any], float]:
        self.model.eval()
        y_true: list[int] = []
        y_pred: list[int] = []
        val_loss = 0.0
        steps = 0

        for batch in val_loader:
            x_0 = batch["oct_t0"].as_tensor().to(self.device, non_blocking=True)
            x_1 = batch["oct_t1"].as_tensor().to(self.device, non_blocking=True)
            targets = batch["label"].to(self.device, non_blocking=True).reshape(-1)

            logits = self._n_slice_forward(x_0, x_1, n_slices) if n_slice_inference else self.model(x_0, x_1)
            loss = loss_fn(logits, targets)
            preds = self.post_trans(logits).detach().cpu().to(torch.int64).reshape(-1).tolist()

            y_true.extend(targets.detach().cpu().tolist())
            y_pred.extend(preds)
            val_loss += float(loss.item())
            steps += 1
            if max_steps is not None and steps >= int(max_steps):
                break

        metrics = compute_task_metrics(y_true, y_pred, task=1)
        return metrics, val_loss / max(1, steps)

    def _save_snapshot(
        self,
        epochs_run: int,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        logs: dict[str, list[float]],
        filename: str,
    ) -> None:
        assert self.output_dir is not None
        target = self.model.module if self.ddp else self.model
        snapshot = {
            "MODEL_STATE": target.state_dict(),
            "OPTIM_STATE": optimizer.state_dict(),
            "LR_SCH": scheduler.state_dict() if hasattr(scheduler, "state_dict") else {},
            "LOGS": logs,
            "EPOCHS_RUN": epochs_run,
        }
        torch.save(snapshot, self.output_dir / filename)
