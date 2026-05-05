"""
Training entry point of the FX Volatility Forecaster  (v2: multi-asset).

The training loop walks the train split (anchor x target_symbol pairs)
in shuffled order. Each step:
    1. Pulls a batch of joint-market FLAT block tensors + per-sample
       target_symbol_id + calendar tensors.
    2. Forward through QFEModel (Predictor.predict_log_returns wraps it).
    3. Weighted MSE loss in log-return space, max weight at h=1 decaying
       to weight_min at h=24.
    4. AdamW + cosine LR with warmup, gradient clipping, mixed precision
       on CUDA.

Every validation_every_steps steps a checkpoint is written
(.safetensors) and validated by calling evaluate(...) from src/test.py
(no duplicated evaluation logic). The all-time best checkpoint (lowest
weighted validation loss) is tracked.

End of training:
    - LAST weights -> model/final.safetensors,
    - test split is evaluated on those last weights via run_test() (re-uses
      src/test.py end to end),
    - reports/train_report.md is written and printed (validation history,
      per-symbol final-test breakdown),
    - if a mid-training checkpoint had lower validation loss than the
      final model, this is loudly flagged.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import torch
import torch.nn as nn
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from . import tui
from . import utils
from .dataset import build_split_dataset, collate
from .model import QFEModel, parameter_breakdown
from .predict import Predictor
from .test import EvaluationResult, evaluate, run_test


# =============================================================================
# Optimizer / scheduler
# =============================================================================

def build_optimizer(model: nn.Module, cfg_train) -> torch.optim.Optimizer:
    name = str(cfg_train.req("optimizer")).lower()
    lr = float(cfg_train.req("learning_rate"))
    wd = float(cfg_train.req("weight_decay"))
    betas = tuple(cfg_train.req("betas"))
    eps = float(cfg_train.req("eps"))
    if name != "adamw":
        raise ValueError(f"only adamw is implemented, got {name!r}")

    decay_params, no_decay_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or n.endswith(".bias") or "norm" in n.lower() \
                or "pos_emb" in n or "asset_emb" in n \
                or "hour_emb" in n or "dow_emb" in n:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": wd},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)


def cosine_with_warmup(step: int, warmup: int, total: int, base_lr: float, min_ratio: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    if total <= warmup:
        return base_lr
    progress = (step - warmup) / max(1, total - warmup)
    cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cos)


# =============================================================================
# Live training state
# =============================================================================

@dataclass
class TrainState:
    step: int = 0
    epoch: int = 0
    epoch_total: int = 0
    samples_seen: int = 0
    samples_total_per_epoch: int = 0
    lr: float = 0.0
    grad_norm: float = 0.0
    last_loss: float = 0.0
    ema_loss: float = 0.0
    started_at: float = field(default_factory=time.time)
    last_step_t: float = field(default_factory=time.time)
    rate_ema_steps: float = 0.0

    loss_buf: tui.RollingBuffer = field(default_factory=lambda: tui.RollingBuffer(256))
    val_loss_buf: tui.RollingBuffer = field(default_factory=lambda: tui.RollingBuffer(64))
    log_lines: Deque[str] = field(default_factory=lambda: deque(maxlen=12))

    val_history: List[Dict[str, Any]] = field(default_factory=list)
    last_validation: Optional[Dict[str, Any]] = None
    best: Optional[Dict[str, Any]] = None

    checkpoints: List[Path] = field(default_factory=list)


def _build_render(cfg, st: TrainState, model: QFEModel, device: torch.device) -> Layout:
    cfg_train = cfg.section("training")
    elapsed = time.time() - st.started_at

    eta_steps = (st.samples_total_per_epoch * st.epoch_total / max(1, int(cfg_train.req("batch_size")))
                 - st.step)
    eta_s = eta_steps / max(1e-6, st.rate_ema_steps)
    header = tui.kv_table(
        f"TRAINING  ·  step {st.step:,}  ·  epoch {st.epoch}/{st.epoch_total}",
        [
            ("model",      f"{utils.human_count_params(model)} params  ·  d_model="
                            f"{model.geometry.d_model}  ·  layers="
                            f"{int(cfg.section('model').section('transformer').req('n_layers'))}"),
            ("device",     utils.device_label(device)),
            ("symbols",    f"{model.geometry.n_symbols} (joint-market input)"),
            ("batch",      f"{int(cfg_train.req('batch_size'))}"),
            ("lr",         f"{st.lr:.2e}"),
            ("throughput", f"{st.rate_ema_steps:.2f} steps/s   "
                            f"({st.rate_ema_steps*int(cfg_train.req('batch_size')):.1f} samples/s)"),
            ("samples",    f"{st.samples_seen:,}/{st.samples_total_per_epoch:,} (epoch)"),
            ("elapsed",    utils.fmt_seconds(elapsed)),
            ("ETA",        utils.fmt_seconds(max(0.0, eta_s))),
            ("loss (last)", f"{st.last_loss:.6f}"),
            ("loss (EMA)",  f"{st.ema_loss:.6f}"),
            ("grad norm",   f"{st.grad_norm:.4f}"),
        ],
    )

    bar_total = max(1, math.ceil(st.samples_total_per_epoch / int(cfg_train.req("batch_size"))))
    bar = tui.UnicodeBar(total=bar_total, desc=f"epoch {st.epoch}", width=44, unit="step")
    bar.current = st.step
    bar.last_n = st.step
    bar.rate_ema = st.rate_ema_steps

    spark_train = tui.sparkline_panel("train loss (rolling, log-MSE weighted)",
                                      st.loss_buf.values(), width=72)
    if len(st.val_loss_buf):
        spark_val = tui.sparkline_panel("validation loss (per checkpoint)",
                                        st.val_loss_buf.values(), width=72)
    else:
        spark_val = Panel(Text("(no validation yet)", style="grey50"),
                          title="validation loss", border_style="grey50", padding=(0, 1))

    if st.last_validation is not None:
        v = st.last_validation
        val_panel = tui.kv_table(
            "last validation",
            [
                ("at step",        f"{v['step']:,}"),
                ("samples",        f"{v['n_samples']:,}"),
                ("weighted loss",  f"{v['weighted_loss']:.6f}"),
                ("MAE log avg",    f"{v['mae_log']:.6f}"),
                ("MAPE %",         f"{v['mape']:.3f}"),
                ("dir. acc. %",    f"{v['dir_acc']*100:.2f}"),
                ("duration",       utils.fmt_seconds(v['seconds'])),
            ],
        )
    else:
        val_panel = Panel(Text("(no validation yet)", style="grey50"),
                          title="last validation", border_style="grey50", padding=(0, 1))

    ckpt_table = Table(show_header=True, header_style="bold magenta",
                       border_style="grey50", expand=True)
    for c in ("step", "val_loss", "MAPE %", "dir.acc. %", "best?", "file"):
        ckpt_table.add_column(c, justify="right")
    for v in st.val_history[-8:]:
        is_best = (st.best is not None and v["step"] == st.best["step"])
        ckpt_table.add_row(
            f"{v['step']:,}", f"{v['weighted_loss']:.6f}",
            f"{v['mape']:.3f}", f"{v['dir_acc']*100:.2f}",
            ("[bold green]★[/bold green]" if is_best else ""),
            Path(v.get("ckpt_path", "")).name,
        )

    log_panel = tui.log_lines_panel("recent events", list(st.log_lines), max_lines=10)

    body = Layout()
    body.split_column(
        Layout(bar.render(), name="bar", size=1),
        Layout(spark_train, name="spark_train", size=4),
        Layout(spark_val, name="spark_val", size=4),
        Layout(name="mid"),
        Layout(log_panel, name="logs", size=12),
    )
    body["mid"].split_row(
        Layout(val_panel, name="val"),
        Layout(Panel(ckpt_table, title="checkpoints", border_style="grey50",
                     padding=(0, 1)), name="ckpts"),
    )

    layout = Layout()
    layout.split_column(
        Layout(header, name="header", size=15),
        Layout(body, name="body"),
    )
    return layout


# =============================================================================
# Saving / pruning
# =============================================================================

def _save_state_safetensors(model: nn.Module, path: Path) -> None:
    utils.ensure_parent(path)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(path))


def _drop_old_checkpoints(ckpts: List[Path], keep_n: int, best_path: Optional[Path]) -> List[Path]:
    if len(ckpts) <= keep_n:
        return ckpts
    to_keep = ckpts[-keep_n:]
    to_drop = ckpts[:-keep_n]
    for p in to_drop:
        if best_path is not None and p.resolve() == best_path.resolve():
            to_keep.insert(0, p)
            continue
        try:
            p.unlink()
        except FileNotFoundError:
            pass
    return to_keep


# =============================================================================
# Validation step
# =============================================================================

def _do_validation(cfg, predictor: Predictor, model: QFEModel, device: torch.device,
                   val_dataset, step: int, ckpt_path: Path, st: TrainState) -> Dict[str, Any]:
    res: EvaluationResult = evaluate(
        cfg, model, val_dataset, device,
        split_name="validation", show_tui=False,
        title=f"validation @ step {step:,}", predictor=predictor,
    )
    record = {
        "step": step, "n_samples": res.n_samples,
        "weighted_loss": res.weighted_loss,
        "mae_log": res.aggregate["mae_log"],
        "rmse_log": res.aggregate["rmse_log"],
        "mae_price": res.aggregate["mae_price"],
        "rmse_price": res.aggregate["rmse_price"],
        "mape": res.aggregate["mape"],
        "dir_acc": res.aggregate["dir_acc"],
        "seconds": res.seconds,
        "ckpt_path": str(ckpt_path),
        "per_horizon": [h.__dict__ for h in res.per_horizon],
        "per_symbol": [s.__dict__ for s in res.per_symbol],
    }
    st.val_history.append(record)
    st.last_validation = record
    st.val_loss_buf.push(res.weighted_loss)
    if st.best is None or record["weighted_loss"] < st.best["weighted_loss"]:
        st.best = record
        st.log_lines.appendleft(
            f"{tui.stamp()}  ★ new best  step {step:,}  val_loss={record['weighted_loss']:.6f}"
        )
    else:
        st.log_lines.appendleft(
            f"{tui.stamp()}    val   step {step:,}  val_loss={record['weighted_loss']:.6f}"
        )
    return record


# =============================================================================
# Final training report
# =============================================================================

def _write_train_report(cfg, model: QFEModel, st: TrainState,
                        final_test: Optional[EvaluationResult],
                        final_path: Path, best_path: Optional[Path],
                        duration_s: float) -> None:
    cfg_train = cfg.section("training")
    out_md = utils.resolve_run_path(cfg, str(cfg_train.section("paths").req("train_report_path")))
    utils.ensure_parent(out_md)
    out_json = utils.resolve_run_path(cfg, str(cfg_train.section("paths").req("train_metrics_json")))
    utils.ensure_parent(out_json)

    payload = {
        "duration_seconds": duration_s,
        "final_step": st.step,
        "epochs": st.epoch_total,
        "params_total": utils.count_params(model),
        "param_breakdown": [(n, c) for n, c in parameter_breakdown(model)],
        "train_loss_curve": st.loss_buf.values(),
        "validation_history": st.val_history,
        "best": st.best,
        "final_path": str(final_path),
        "best_path": str(best_path) if best_path else None,
        "final_test": final_test.to_dict() if final_test is not None else None,
    }
    utils.write_json(out_json, payload)

    L: List[str] = []
    L.append("# Training report")
    L.append("")
    L.append(f"- duration: **{utils.fmt_seconds(duration_s)}**")
    L.append(f"- final step: **{st.step:,}**")
    L.append(f"- epochs: **{st.epoch_total}**")
    L.append(f"- final model: `{final_path}`")
    if best_path is not None and st.best is not None:
        L.append(f"- best checkpoint: `{best_path}` (val loss "
                 f"{st.best['weighted_loss']:.6f} @ step {st.best['step']:,})")
    L.append("")
    L.append("## Model")
    L.append("")
    L.append("| component | parameters |")
    L.append("|---|---:|")
    for n, c in parameter_breakdown(model):
        L.append(f"| {n} | {c:,} |")
    L.append("")
    L.append("## Validation history (every checkpoint)")
    L.append("")
    L.append("| step | val loss | MAE log | MAPE % | dir.acc. % | duration |")
    L.append("|---:|---:|---:|---:|---:|---:|")
    for v in st.val_history:
        L.append(
            f"| {v['step']:,} | {v['weighted_loss']:.6f} | {v['mae_log']:.6f} | "
            f"{v['mape']:.3f} | {v['dir_acc']*100:.2f} | {utils.fmt_seconds(v['seconds'])} |"
        )
    L.append("")
    if final_test is not None:
        L.append("## Final test report (on last weights)")
        L.append("")
        L.append(f"- samples (anchor × symbol): **{final_test.n_samples:,}**")
        L.append(f"- weighted loss: **{final_test.weighted_loss:.6f}**")
        L.append(f"- MAE log (avg): **{final_test.aggregate['mae_log']:.6f}**")
        L.append(f"- MAPE %: **{final_test.aggregate['mape']:.3f}**")
        L.append(f"- dir. acc. %: **{final_test.aggregate['dir_acc']*100:.2f}**")
        L.append("")
        L.append("### Per-symbol final test")
        L.append("")
        L.append("| symbol | samples | weighted loss | MAE log | MAPE % | dir.acc. % |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for s in final_test.per_symbol:
            L.append(
                f"| {s.symbol} | {s.n//final_test.horizon:,} | {s.weighted_loss:.6f} | "
                f"{s.mae_log:.5f} | {s.mape:.3f} | {s.directional_accuracy*100:.2f} |"
            )
        L.append("")
        L.append("### Per-horizon final test")
        L.append("")
        L.append("| h | MAE log | RMSE log | MAPE % | dir.acc. % |")
        L.append("|---:|---:|---:|---:|---:|")
        for ph in final_test.per_horizon:
            L.append(
                f"| {ph.horizon} | {ph.mae_log:.5f} | {ph.rmse_log:.5f} | "
                f"{ph.mape:.3f} | {ph.directional_accuracy*100:.2f} |"
            )
        L.append("")
        if st.best is not None and final_test.weighted_loss > st.best["weighted_loss"]:
            L.append("## ⚠ Final ≠ Best")
            L.append("")
            L.append(
                f"Final weights produced a worse validation weighted loss "
                f"({final_test.weighted_loss:.6f}) than the best mid-training "
                f"checkpoint (step {st.best['step']:,}, val_loss "
                f"{st.best['weighted_loss']:.6f}). Both files are kept on disk:\n\n"
                f"- `{final_path}` (final weights, evaluated above)\n"
                f"- `{st.best['ckpt_path']}` (best by validation)\n"
            )
    out_md.write_text("\n".join(L), encoding="utf-8")


# =============================================================================
# Main entry point
# =============================================================================

def run_training(cfg=None) -> Dict[str, Any]:
    if cfg is None:
        cfg = utils.load_config()

    cfg_train = cfg.section("training")
    cfg_loss = cfg_train.section("loss")
    cfg_paths = cfg_train.section("paths")
    cfg_logging = cfg.section("logging")

    utils.set_global_seed(int(cfg_train.req("seed")))
    device = utils.select_device(str(cfg_train.req("device")))

    tui.section("TRAIN  -  load model & data")
    tui.info(f"device : {utils.device_label(device)}")
    target_type = str(cfg.section("model").section("output_head").req("target_type"))
    tui.info(f"target type : {target_type}"
             + ("   [VOL MODE — dir.acc % is meaningless, see vol analysis after training]"
                if target_type == "log_abs_return" else ""))

    symbols = list(cfg.section("data").req("symbols"))
    macro_cfg = cfg.section("data").section("macro")
    macro_names = (
        [e["name"] for e in macro_cfg.req("series")]
        if bool(macro_cfg.req("enabled")) else []
    )
    event_names: list = []
    try:
        ec = cfg.section("data").section("event_calendar")
        if bool(ec.req("enabled")):
            event_names = list(ec.req("events"))
    except Exception:
        pass
    har_feature_names: list = []
    try:
        hf = cfg.section("data").section("har_features")
        if bool(hf.req("enabled")):
            har_feature_names = list(hf.req("feature_names"))
    except Exception:
        pass
    n_event_cols = 2 * len(event_names)
    n_har_features = len(har_feature_names)
    model = QFEModel(cfg, n_symbols=len(symbols),
                     n_macro=len(macro_names), n_event_cols=n_event_cols,
                     n_har_features=n_har_features).to(device)
    n_params = utils.count_params(model)
    tui.info(f"model  : {utils.human_count_params(model)} parameters ({n_params:,})")
    breakdown_table = Table(show_header=True, header_style="bold magenta",
                            border_style="grey50", expand=False)
    for c in ("component", "parameters"):
        breakdown_table.add_column(c, justify="right")
    for name, c in parameter_breakdown(model):
        breakdown_table.add_row(name, f"{c:,}")
    tui.get_console().print(Panel(breakdown_table, title="parameter breakdown",
                                  border_style="grey50", padding=(0, 1)))

    features = list(cfg.section("data").req("csv_columns_per_candle"))
    spec = utils.build_sample_spec(cfg.section("model"), symbols, features,
                                   macro_names=macro_names, event_names=event_names,
                                   har_feature_names=har_feature_names)
    predictor = Predictor(model=model, device=device, spec=spec)

    train_ds = build_split_dataset(cfg, "train")
    val_ds = build_split_dataset(cfg, "validation")
    tui.info(f"train samples (anchor × symbol) : {len(train_ds):,}")
    tui.info(f"val   samples (anchor × symbol) : {len(val_ds):,}")
    tui.info(f"distinct anchors  train/val     : {train_ds.n_anchors:,} / {val_ds.n_anchors:,}")

    bs = int(cfg_train.req("batch_size"))
    nw = int(cfg_train.req("num_workers"))
    pm = bool(cfg_train.req("pin_memory"))
    pf = int(cfg_train.req("prefetch_factor"))
    persistent = bool(cfg_train.req("persistent_workers"))
    epochs = int(cfg_train.req("epochs"))
    shuffle = bool(cfg_train.req("shuffle"))

    loader_gen = torch.Generator()
    loader_gen.manual_seed(int(cfg_train.req("seed")))

    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=shuffle,
        num_workers=nw, pin_memory=pm and device.type == "cuda",
        collate_fn=collate,
        prefetch_factor=pf if nw > 0 else None,
        persistent_workers=persistent if nw > 0 else False,
        drop_last=True,
        generator=loader_gen if shuffle else None,
    )
    steps_per_epoch = math.ceil(len(train_ds) / bs)
    total_steps = steps_per_epoch * epochs
    tui.info(f"shuffle       : {shuffle}")
    tui.info(f"steps / epoch : {steps_per_epoch:,}")
    tui.info(f"total steps   : {total_steps:,}")

    opt = build_optimizer(model, cfg_train)
    base_lr = float(cfg_train.req("learning_rate"))
    warmup = int(cfg_train.req("warmup_steps"))
    min_ratio = float(cfg_train.req("min_lr_ratio"))
    grad_clip = float(cfg_train.req("grad_clip_norm"))
    horizon = int(cfg.section("model").req("prediction_horizon_hours"))
    h_w = utils.horizon_weights(cfg_loss, horizon).to(device)

    use_amp = bool(cfg_train.req("amp")) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    st = TrainState(epoch_total=epochs, samples_total_per_epoch=len(train_ds))

    log_every = int(cfg_train.req("log_every_steps"))
    val_every = int(cfg_train.req("validation_every_steps"))
    ckpt_every = int(cfg_train.req("checkpoint_every_steps"))
    keep_n = int(cfg_train.req("keep_last_n_checkpoints"))
    refresh_hz = int(cfg_logging.req("refresh_per_second"))

    ckpts_dir = utils.ensure_dir(utils.resolve_run_path(cfg, str(cfg_paths.req("checkpoints_dir"))))
    final_path = utils.resolve_run_path(cfg, str(cfg_paths.req("final_model_path")))
    best_marker = utils.resolve_run_path(cfg, str(cfg_paths.req("best_marker_path")))

    tui.info(f"checkpoints   : {ckpts_dir}/  (every {ckpt_every:,} steps)")
    tui.info(f"validation    : every {val_every:,} steps")
    tui.info(f"final model   : {final_path}")

    started = time.time()
    last_t = time.time()

    with tui.LiveScreen(refresh_per_second=refresh_hz) as live:
        for epoch in range(1, epochs + 1):
            st.epoch = epoch
            for batch in train_loader:
                model.train()
                blocks_flat = batch["blocks_flat"].to(device, non_blocking=True)
                target = batch["target"].to(device, non_blocking=True)
                sid = batch["target_symbol_id"].to(device, non_blocking=True)
                hod = batch["hour_of_day"].to(device, non_blocking=True)
                dow = batch["day_of_week"].to(device, non_blocking=True)

                lr = cosine_with_warmup(st.step, warmup, total_steps, base_lr, min_ratio)
                for g in opt.param_groups:
                    g["lr"] = lr

                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        pred = model(blocks_flat, target_symbol_id=sid,
                                     hour_of_day=hod, day_of_week=dow)
                        mse = (pred - target) ** 2
                        loss = (mse * h_w.unsqueeze(0)).sum(dim=-1).mean()
                else:
                    pred = model(blocks_flat, target_symbol_id=sid,
                                 hour_of_day=hod, day_of_week=dow)
                    mse = (pred - target) ** 2
                    loss = (mse * h_w.unsqueeze(0)).sum(dim=-1).mean()

                opt.zero_grad(set_to_none=True)
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    opt.step()

                st.step += 1
                st.samples_seen += pred.shape[0]
                now = time.time()
                inst_rate = 1.0 / max(1e-6, now - last_t)
                st.rate_ema_steps = 0.2 * inst_rate + 0.8 * st.rate_ema_steps if st.rate_ema_steps else inst_rate
                last_t = now
                lv = float(loss.item())
                st.last_loss = lv
                st.ema_loss = 0.05 * lv + 0.95 * st.ema_loss if st.ema_loss else lv
                st.lr = lr
                st.grad_norm = float(gnorm.item()) if hasattr(gnorm, "item") else float(gnorm)
                st.loss_buf.push(lv)

                if st.step % log_every == 0:
                    st.log_lines.appendleft(
                        f"{tui.stamp()}  step {st.step:>7,}  "
                        f"loss={lv:.6f}  ema={st.ema_loss:.6f}  "
                        f"lr={lr:.2e}  gnorm={st.grad_norm:.3f}  "
                        f"r={st.rate_ema_steps:.2f}/s"
                    )

                # ---- checkpointing (best-effort) ------------------------------
                if st.step % ckpt_every == 0:
                    ckpt_path = ckpts_dir / f"step_{st.step:09d}.safetensors"
                    try:
                        _save_state_safetensors(model, ckpt_path)
                        st.checkpoints.append(ckpt_path)
                        st.log_lines.appendleft(f"{tui.stamp()}  ✎ saved  {ckpt_path.name}")
                        # Rolling overwrite of model/final.safetensors so even
                        # if the rest of training dies the user still has the
                        # latest model accessible at the standard path.
                        try:
                            _save_state_safetensors(model, final_path)
                        except Exception as e:
                            st.log_lines.appendleft(
                                f"{tui.stamp()}  ! rolling final save failed: {type(e).__name__}: {e}"
                            )
                    except Exception as e:
                        st.log_lines.appendleft(
                            f"{tui.stamp()}  ! checkpoint save failed: {type(e).__name__}: {e}"
                        )

                # ---- validation (best-effort, never kills training) ----------
                if st.step % val_every == 0:
                    ckpt_path_for_val = (st.checkpoints[-1] if st.checkpoints
                                         else ckpts_dir / f"step_{st.step:09d}.safetensors")
                    if not ckpt_path_for_val.exists():
                        try:
                            _save_state_safetensors(model, ckpt_path_for_val)
                            st.checkpoints.append(ckpt_path_for_val)
                        except Exception as e:
                            st.log_lines.appendleft(
                                f"{tui.stamp()}  ! pre-val ckpt save failed: {type(e).__name__}: {e}"
                            )
                    try:
                        _do_validation(cfg, predictor, model, device, val_ds,
                                       st.step, ckpt_path_for_val, st)
                        if st.best is not None:
                            try:
                                utils.write_json(best_marker, {
                                    "step": st.best["step"],
                                    "weighted_loss": st.best["weighted_loss"],
                                    "ckpt_path": st.best["ckpt_path"],
                                })
                            except Exception as e:
                                st.log_lines.appendleft(
                                    f"{tui.stamp()}  ! best marker write failed: {type(e).__name__}: {e}"
                                )
                        best_p = Path(st.best["ckpt_path"]) if st.best is not None else None
                        st.checkpoints = _drop_old_checkpoints(st.checkpoints, keep_n, best_p)
                    except Exception as e:
                        # Most common offender on macOS Py 3.14: BrokenPipeError
                        # spawning DataLoader workers. We log loudly and resume
                        # training so 4h of work isn't lost to a 1-line error.
                        st.log_lines.appendleft(
                            f"{tui.stamp()}  ! validation FAILED at step {st.step:,}: "
                            f"{type(e).__name__}: {e}"
                        )

                live.update(_build_render(cfg, st, model, device))

    duration_s = time.time() - started
    tui.ok(f"training loop finished in {utils.fmt_seconds(duration_s)}")

    # =========================================================================
    # End-of-training cleanup. Every operation here is wrapped so that the
    # failure of one (e.g. final test crashing on a DataLoader spawn issue)
    # cannot prevent the others from running. No matter what fails, by the
    # end of this function the user has at minimum:
    #   - the latest weights at model/final.safetensors
    #   - the best-by-validation pointer in model/checkpoints/best.json
    #   - some training report written, even if test couldn't run
    # =========================================================================

    # --- 1) save the LAST weights (always) ---
    try:
        _save_state_safetensors(model, final_path)
        tui.ok(f"saved final weights -> {final_path}")
    except Exception as e:
        tui.err(f"final save FAILED ({type(e).__name__}: {e}). "
                f"Latest rolling save at {final_path} (if any) and the most "
                f"recent step_*.safetensors in {ckpts_dir} are recoverable.")

    # --- 2) final test on the test split (best-effort) ---
    final_test: Optional[EvaluationResult] = None
    try:
        tui.section("FINAL TEST  -  evaluate the LAST weights on test split")
        final_test = run_test(cfg, model_path=final_path)
    except Exception as e:
        tui.err(f"final test FAILED ({type(e).__name__}: {e}). "
                f"You can re-run it later: `python run.py test`.")

    # --- 3) compare best-vs-final, only meaningful if final_test ran ---
    best_path: Optional[Path] = None
    if st.best is not None:
        best_path = Path(st.best["ckpt_path"])
        if final_test is not None and best_path.exists() \
                and st.best["weighted_loss"] < final_test.weighted_loss:
            tui.section("⚠ MID-TRAIN CHECKPOINT BEAT THE FINAL MODEL")
            tui.warn(f"best checkpoint:  {best_path.name}  "
                     f"val_loss={st.best['weighted_loss']:.6f} (step {st.best['step']:,})")
            tui.warn(f"final model:      {final_path.name}  "
                     f"test_loss={final_test.weighted_loss:.6f}")
            tui.warn("both files are preserved on disk; see training report for details.")

    # --- 4) write training report (best-effort; partial if test failed) ---
    try:
        _write_train_report(cfg, model, st, final_test, final_path, best_path, duration_s)
        tui.ok(f"wrote {utils.repo_path(str(cfg_paths.req('train_report_path')))}")
        tui.ok(f"wrote {utils.repo_path(str(cfg_paths.req('train_metrics_json')))}")
    except Exception as e:
        tui.err(f"report write FAILED ({type(e).__name__}: {e}). "
                f"Validation history is still in memory but couldn't be persisted.")

    return {
        "final_path": str(final_path),
        "best_path": str(best_path) if best_path else None,
        "final_test_weighted_loss": (final_test.weighted_loss if final_test is not None else None),
        "best_val_weighted_loss": (st.best["weighted_loss"] if st.best else None),
        "duration_s": duration_s,
    }


if __name__ == "__main__":
    run_training()
