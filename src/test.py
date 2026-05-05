"""
Evaluation entry point  (v2: multi-asset).

Same two roles as before:
    1. Programmatic: train.py imports `evaluate(...)` to validate every
       checkpoint and to produce the final test report (no duplicated
       evaluation logic anywhere).
    2. Standalone: `python run.py test` loads model/final.safetensors,
       walks the test split end-to-end, prints a live TUI and writes
       JSON + markdown reports to disk.

Metrics are reported per-horizon (h=1..24) and aggregated, AND broken
down per target symbol (since one trained model now predicts all 10
symbols).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.console import Group
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from . import tui
from . import utils
from .dataset import JointMarketDataset, build_split_dataset, collate
from .model import QFEModel
from .predict import Predictor


# =============================================================================
# Result containers
# =============================================================================

@dataclass
class HorizonMetrics:
    horizon: int
    n: int
    mae_log: float
    rmse_log: float
    mae_price: float
    rmse_price: float
    mape: float
    directional_accuracy: float


@dataclass
class PerSymbolMetrics:
    symbol: str
    n: int
    weighted_loss: float
    mae_log: float
    rmse_log: float
    mae_price: float
    rmse_price: float
    mape: float
    directional_accuracy: float


@dataclass
class EvaluationResult:
    split: str
    n_samples: int
    horizon: int
    seconds: float
    weighted_loss: float
    aggregate: Dict[str, float]
    per_horizon: List[HorizonMetrics]
    per_symbol: List[PerSymbolMetrics]
    tradeability: Optional[Any] = None     # TradeabilityReport or None
    started_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "split": self.split,
            "n_samples": self.n_samples,
            "horizon": self.horizon,
            "seconds": self.seconds,
            "weighted_loss": self.weighted_loss,
            "aggregate": self.aggregate,
            "tradeability": self.tradeability.to_dict() if self.tradeability else None,
            "per_horizon": [h.__dict__ for h in self.per_horizon],
            "per_symbol": [s.__dict__ for s in self.per_symbol],
        }


# =============================================================================
# Loading helpers
# =============================================================================

def load_model_from_safetensors(model: QFEModel, path: Path, device: torch.device) -> QFEModel:
    state = load_file(str(path), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        tui.warn(f"missing keys when loading {path.name}: {missing[:6]}{'...' if len(missing)>6 else ''}")
    if unexpected:
        tui.warn(f"unexpected keys when loading {path.name}: {unexpected[:6]}{'...' if len(unexpected)>6 else ''}")
    model.to(device)
    model.eval()
    return model


# =============================================================================
# Core evaluation loop
# =============================================================================

@torch.no_grad()
def evaluate(
    cfg,
    model: QFEModel,
    dataset: JointMarketDataset,
    device: torch.device,
    split_name: str,
    *,
    batch_size: Optional[int] = None,
    show_tui: bool = False,
    title: Optional[str] = None,
    predictor: Optional[Predictor] = None,
) -> EvaluationResult:
    cfg_test = cfg.section("test")
    cfg_train_loss = cfg.section("training").section("loss")
    bs = int(batch_size if batch_size is not None else cfg_test.req("batch_size"))
    nw = int(cfg_test.req("num_workers"))
    pm = bool(cfg_test.req("pin_memory"))
    horizon = dataset.spec.horizon_hours
    symbols = list(dataset.spec.symbols)

    if predictor is None:
        predictor = Predictor(model=model, device=device, spec=dataset.spec)

    loader = DataLoader(
        dataset, batch_size=bs, shuffle=False,
        num_workers=nw, pin_memory=pm and device.type == "cuda",
        collate_fn=collate, persistent_workers=False, drop_last=False,
    )
    n_total = len(dataset)

    # Per-horizon accumulators (overall)
    sum_abs_log   = np.zeros(horizon, dtype=np.float64)
    sum_sq_log    = np.zeros(horizon, dtype=np.float64)
    sum_abs_price = np.zeros(horizon, dtype=np.float64)
    sum_sq_price  = np.zeros(horizon, dtype=np.float64)
    sum_mape      = np.zeros(horizon, dtype=np.float64)
    sum_dir       = np.zeros(horizon, dtype=np.int64)
    cnt_h         = np.zeros(horizon, dtype=np.int64)

    # Per-symbol accumulators (one set per symbol)
    sym_acc = {
        s: dict(
            sum_abs_log=0.0, sum_sq_log=0.0,
            sum_abs_price=0.0, sum_sq_price=0.0,
            sum_mape=0.0, sum_dir=0, cnt=0,
            wl_sum=0.0, wl_w=0.0,
        ) for s in symbols
    }

    h_w = utils.horizon_weights(cfg_train_loss, horizon).to(device)
    weighted_loss_sum = 0.0
    weighted_loss_w = 0.0
    samples_done = 0

    # Accumulate full prediction arrays for the post-loop tradeability analysis.
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    all_anchors: List[np.ndarray] = []
    all_sids: List[np.ndarray] = []

    model.eval()
    bar = tui.UnicodeBar(total=max(1, math.ceil(n_total / bs)),
                         desc=f"eval[{split_name}]", width=44, unit="batch")
    started = time.time()

    def render() -> Layout:
        elapsed = time.time() - started
        rate = samples_done / max(1e-6, elapsed)
        agg = _aggregate_so_far(
            sum_abs_log, sum_sq_log, sum_abs_price, sum_sq_price,
            sum_mape, sum_dir, cnt_h, weighted_loss_sum, weighted_loss_w,
        )
        header = tui.kv_table(
            title or f"EVALUATION  ·  split={split_name}",
            [
                ("samples done",  f"{samples_done:,}/{n_total:,}"),
                ("samples / sec", f"{rate:.1f}"),
                ("elapsed",       utils.fmt_seconds(elapsed)),
                ("weighted loss", f"{agg['weighted_loss']:.6f}"),
                ("MAE  log (avg)", f"{agg['mae_log']:.6f}"),
                ("dir. acc. (avg %)", f"{agg['dir_acc']*100:.2f}"),
            ],
        )
        body = Group(bar.render(), Text(""),
                     _per_horizon_table(sum_abs_log, sum_sq_log, sum_abs_price,
                                        sum_sq_price, sum_mape, sum_dir, cnt_h),
                     Text(""),
                     _per_symbol_table(sym_acc, symbols))
        layout = Layout()
        layout.split_column(
            Layout(header, name="hdr", size=10),
            Layout(Panel(body, border_style="cyan", padding=(0, 1)), name="body"),
        )
        return layout

    refresh_hz = int(cfg.section("logging").req("refresh_per_second"))
    live = tui.LiveScreen(refresh_per_second=refresh_hz) if show_tui else None
    if live is not None:
        live.__enter__()
    try:
        for bi, batch in enumerate(loader):
            blocks_flat = batch["blocks_flat"]
            target = batch["target"].to(device, non_blocking=True)
            anchor_price = batch["anchor_price"].to(device, non_blocking=True)
            sid = batch["target_symbol_id"]
            hod = batch["hour_of_day"]
            dow = batch["day_of_week"]

            pred_log = predictor.predict_log_returns(blocks_flat, sid,
                                                     hour_of_day=hod, day_of_week=dow)

            mse = (pred_log - target) ** 2
            wl_per_sample = (mse * h_w.unsqueeze(0)).sum(dim=-1)             # (B,)
            wl = wl_per_sample.mean()
            B = pred_log.shape[0]
            weighted_loss_sum += float(wl.item()) * B
            weighted_loss_w += B

            err_log = (pred_log - target).detach().cpu().numpy()
            all_preds.append(pred_log.detach().cpu().numpy())
            all_targets.append(target.detach().cpu().numpy())
            all_anchors.append(anchor_price.detach().cpu().numpy())
            all_sids.append(sid.detach().cpu().numpy())
            sum_abs_log += np.abs(err_log).sum(axis=0)
            sum_sq_log  += (err_log ** 2).sum(axis=0)

            anchor = anchor_price.detach().cpu().numpy()
            pred_log_np = pred_log.detach().cpu().numpy()
            target_np = target.detach().cpu().numpy()
            pred_price = anchor[:, None] * np.exp(pred_log_np)
            true_price = anchor[:, None] * np.exp(target_np)
            err_price = pred_price - true_price
            sum_abs_price += np.abs(err_price).sum(axis=0)
            sum_sq_price  += (err_price ** 2).sum(axis=0)
            sum_mape += (np.abs(err_price) / np.maximum(true_price, 1e-12)).sum(axis=0) * 100.0

            dir_pred = np.sign(pred_log_np)
            dir_true = np.sign(target_np)
            sum_dir += np.sum(dir_pred == dir_true, axis=0).astype(np.int64)
            cnt_h += B

            # Per-symbol attribution
            sid_np = sid.numpy()
            wl_per_sample_np = wl_per_sample.detach().cpu().numpy()
            mape_per_sample = (np.abs(err_price) / np.maximum(true_price, 1e-12)).sum(axis=1) * 100.0 / horizon
            for k in range(B):
                s = symbols[int(sid_np[k])]
                acc = sym_acc[s]
                acc["sum_abs_log"]   += float(np.abs(err_log[k]).sum())
                acc["sum_sq_log"]    += float((err_log[k] ** 2).sum())
                acc["sum_abs_price"] += float(np.abs(err_price[k]).sum())
                acc["sum_sq_price"]  += float((err_price[k] ** 2).sum())
                acc["sum_mape"]      += float(mape_per_sample[k]) * horizon  # store sum, divide at the end
                acc["sum_dir"]       += int((dir_pred[k] == dir_true[k]).sum())
                acc["cnt"]           += horizon
                acc["wl_sum"]        += float(wl_per_sample_np[k])
                acc["wl_w"]          += 1

            samples_done += B
            bar.update(bi + 1)
            if live is not None:
                live.update(render())
    finally:
        if live is not None:
            live.update(render())
            live.__exit__(None, None, None)

    elapsed = time.time() - started
    per_horizon = _build_per_horizon(sum_abs_log, sum_sq_log, sum_abs_price,
                                     sum_sq_price, sum_mape, sum_dir, cnt_h)
    aggregate = _aggregate_so_far(sum_abs_log, sum_sq_log, sum_abs_price,
                                  sum_sq_price, sum_mape, sum_dir, cnt_h,
                                  weighted_loss_sum, weighted_loss_w)
    per_symbol = _build_per_symbol(sym_acc, symbols)

    # ---- tradeability analysis (predict-zero baseline + stratified + backtest) ----
    tradeability_report = None
    try:
        from . import tradeability as _td
        cfg_an = cfg.section("test").section("analysis")
        if bool(cfg_an.req("enabled")) and all_preds:
            preds_np = np.concatenate(all_preds, axis=0)
            targets_np = np.concatenate(all_targets, axis=0)
            anchors_np = np.concatenate(all_anchors, axis=0)
            target_only = cfg.section("data").get("target_only_symbol", None)
            # Span of the split in hours for annual-extrapolation scaling.
            ts = dataset._table.timestamps_ms
            test_hours = float((ts[-1] - ts[0]) / (3600 * 1000)) if ts.size > 1 else 0.0
            tradeability_report = _td.build_report(
                cfg, split=split_name, target_symbol=target_only,
                preds=preds_np, targets=targets_np, anchors=anchors_np,
                horizon_weights_np=h_w.cpu().numpy(),
                test_hours=test_hours,
            )
    except Exception as e:
        tui.warn(f"tradeability analysis failed: {type(e).__name__}: {e}")

    return EvaluationResult(
        split=split_name,
        n_samples=n_total,
        horizon=horizon,
        seconds=elapsed,
        weighted_loss=aggregate["weighted_loss"],
        aggregate=aggregate,
        per_horizon=per_horizon,
        per_symbol=per_symbol,
        tradeability=tradeability_report,
    )


# =============================================================================
# Aggregation / rendering
# =============================================================================

def _build_per_horizon(sum_abs_log, sum_sq_log, sum_abs_price, sum_sq_price,
                       sum_mape, sum_dir, cnt) -> List[HorizonMetrics]:
    horizon = sum_abs_log.shape[0]
    out: List[HorizonMetrics] = []
    for h in range(horizon):
        n = int(cnt[h]) if cnt[h] > 0 else 1
        out.append(HorizonMetrics(
            horizon=h + 1, n=int(cnt[h]),
            mae_log=float(sum_abs_log[h] / n),
            rmse_log=float(math.sqrt(sum_sq_log[h] / n)),
            mae_price=float(sum_abs_price[h] / n),
            rmse_price=float(math.sqrt(sum_sq_price[h] / n)),
            mape=float(sum_mape[h] / n),
            directional_accuracy=float(sum_dir[h] / n),
        ))
    return out


def _build_per_symbol(sym_acc, symbols) -> List[PerSymbolMetrics]:
    out: List[PerSymbolMetrics] = []
    for s in symbols:
        a = sym_acc[s]
        n = max(1, a["cnt"])
        out.append(PerSymbolMetrics(
            symbol=s, n=int(a["cnt"]),
            weighted_loss=float(a["wl_sum"] / max(1, a["wl_w"])),
            mae_log=float(a["sum_abs_log"] / n),
            rmse_log=float(math.sqrt(a["sum_sq_log"] / n)),
            mae_price=float(a["sum_abs_price"] / n),
            rmse_price=float(math.sqrt(a["sum_sq_price"] / n)),
            mape=float(a["sum_mape"] / n),
            directional_accuracy=float(a["sum_dir"] / n),
        ))
    return out


def _aggregate_so_far(sum_abs_log, sum_sq_log, sum_abs_price, sum_sq_price,
                      sum_mape, sum_dir, cnt,
                      weighted_loss_sum: float = 0.0, weighted_loss_w: float = 0.0) -> Dict[str, float]:
    n = max(1, int(cnt.sum()))
    return {
        "mae_log":   float(sum_abs_log.sum() / n),
        "rmse_log":  float(math.sqrt(sum_sq_log.sum() / n)),
        "mae_price": float(sum_abs_price.sum() / n),
        "rmse_price": float(math.sqrt(sum_sq_price.sum() / n)),
        "mape":      float(sum_mape.sum() / n),
        "dir_acc":   float(sum_dir.sum() / n),
        "weighted_loss": float(weighted_loss_sum / max(1.0, weighted_loss_w)),
    }


def _per_horizon_table(sum_abs_log, sum_sq_log, sum_abs_price, sum_sq_price,
                       sum_mape, sum_dir, cnt) -> Panel:
    horizon = sum_abs_log.shape[0]
    t = Table(show_header=True, header_style="bold magenta", border_style="grey50", expand=True)
    for c in ("h", "n", "MAE log", "RMSE log", "MAE $", "RMSE $", "MAPE %", "dir.acc. %"):
        t.add_column(c, justify="right")
    for h in range(horizon):
        n = int(cnt[h]) if cnt[h] > 0 else 1
        t.add_row(
            f"{h+1}", f"{int(cnt[h]):,}",
            f"{sum_abs_log[h] / n:.5f}", f"{math.sqrt(sum_sq_log[h] / n):.5f}",
            f"{sum_abs_price[h] / n:,.2f}", f"{math.sqrt(sum_sq_price[h] / n):,.2f}",
            f"{sum_mape[h] / n:.3f}", f"{(sum_dir[h] / n) * 100.0:.2f}",
        )
    return Panel(t, title="per-horizon (aggregated across symbols)",
                 border_style="grey50", padding=(0, 1))


def _per_symbol_table(sym_acc, symbols) -> Panel:
    t = Table(show_header=True, header_style="bold magenta", border_style="grey50", expand=True)
    for c in ("symbol", "n", "weighted loss", "MAE log", "MAPE %", "dir.acc. %"):
        t.add_column(c, justify="right")
    for s in symbols:
        a = sym_acc[s]
        if a["cnt"] == 0:
            t.add_row(s, "0", "-", "-", "-", "-")
            continue
        n = a["cnt"]
        t.add_row(
            s, f"{a['cnt']//24:,}",
            f"{a['wl_sum'] / max(1, a['wl_w']):.6f}",
            f"{a['sum_abs_log'] / n:.5f}",
            f"{a['sum_mape'] / n:.3f}",
            f"{(a['sum_dir'] / n) * 100.0:.2f}",
        )
    return Panel(t, title="per-symbol", border_style="grey50", padding=(0, 1))


# =============================================================================
# Report writers
# =============================================================================

def _is_vol_mode(result: EvaluationResult) -> bool:
    from . import tradeability as _td
    return isinstance(result.tradeability, _td.VolReport)


def write_markdown_report(path: Path, result: EvaluationResult, model_path: Path) -> None:
    utils.ensure_parent(path)
    vol_mode = _is_vol_mode(result)
    L: List[str] = []
    L.append(f"# Test report ({result.split})")
    L.append("")
    L.append(f"- model file: `{model_path}`")
    L.append(f"- samples (= anchor × symbol pairs): **{result.n_samples:,}**  ·  horizon: **{result.horizon}h**")
    L.append(f"- duration: **{utils.fmt_seconds(result.seconds)}**")
    L.append(f"- weighted loss (training-equivalent): **{result.weighted_loss:.6f}**")
    if vol_mode:
        L.append(f"- target type: **log_abs_return** (predicting log|return| per horizon)")
        L.append("")
        L.append("> **Vol mode.** The aggregate `dir.acc %` and `MAPE %` columns "
                 "below are computed on the log-vol target tensor and are NOT "
                 "meaningful in this mode (dir.acc trends to ~100% because "
                 "the target sign is constant; MAPE assumes a price target). "
                 "The meaningful evaluation is the **Vol analysis** section "
                 "at the bottom (per-horizon Spearman IC, calibration, "
                 "top-decile vol lift).")
    L.append("")
    L.append("## Aggregate metrics (across all symbols + horizons)")
    L.append("")
    L.append("| metric | value |")
    L.append("|---|---|")
    for k, v in result.aggregate.items():
        if k.endswith("price"):
            L.append(f"| {k} | {v:,.4f} |")
        elif k == "dir_acc":
            L.append(f"| {k} | {v*100:.2f} % |")
        elif k == "mape":
            L.append(f"| {k} | {v:.3f} % |")
        else:
            L.append(f"| {k} | {v:.6f} |")
    L.append("")
    L.append("## Per-symbol")
    L.append("")
    L.append("| symbol | samples | weighted loss | MAE log | MAE $ | MAPE % | dir.acc. % |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for s in result.per_symbol:
        L.append(
            f"| {s.symbol} | {s.n//result.horizon:,} | {s.weighted_loss:.6f} | "
            f"{s.mae_log:.5f} | {s.mae_price:,.4f} | {s.mape:.3f} | {s.directional_accuracy*100:.2f} |"
        )
    L.append("")
    L.append("## Per-horizon (aggregated across symbols)")
    L.append("")
    L.append("| h | n | MAE log | RMSE log | MAE $ | RMSE $ | MAPE % | dir.acc. % |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ph in result.per_horizon:
        L.append(
            f"| {ph.horizon} | {ph.n:,} | {ph.mae_log:.5f} | {ph.rmse_log:.5f} | "
            f"{ph.mae_price:,.4f} | {ph.rmse_price:,.4f} | "
            f"{ph.mape:.3f} | {ph.directional_accuracy*100:.2f} |"
        )

    # Tradeability section (predict-zero baseline + stratified + backtest)
    if result.tradeability is not None:
        from . import tradeability as _td
        L.append(_td.format_markdown_section(result.tradeability, result.weighted_loss))

    path.write_text("\n".join(L), encoding="utf-8")


def render_final(result: EvaluationResult) -> None:
    tui.section(f"FINAL EVALUATION REPORT  ·  split={result.split}")
    tui.get_console().print(tui.kv_table(
        "summary",
        [
            ("samples", f"{result.n_samples:,}"),
            ("horizon", f"{result.horizon}h"),
            ("duration", utils.fmt_seconds(result.seconds)),
            ("weighted loss", f"{result.weighted_loss:.6f}"),
            ("MAE log (avg)", f"{result.aggregate['mae_log']:.6f}"),
            ("MAE  $ (avg)",  f"{result.aggregate['mae_price']:,.4f}"),
            ("MAPE %", f"{result.aggregate['mape']:.3f}"),
            ("dir. acc. % (avg)", f"{result.aggregate['dir_acc']*100:.2f}"),
        ],
    ))
    # per-symbol
    t = Table(show_header=True, header_style="bold magenta", border_style="grey50", expand=True)
    for c in ("symbol", "samples", "weighted loss", "MAE log", "MAPE %", "dir.acc. %"):
        t.add_column(c, justify="right")
    for s in result.per_symbol:
        t.add_row(
            s.symbol, f"{s.n//result.horizon:,}",
            f"{s.weighted_loss:.6f}", f"{s.mae_log:.5f}",
            f"{s.mape:.3f}", f"{s.directional_accuracy*100:.2f}",
        )
    tui.get_console().print(Panel(t, title="per-symbol", border_style="cyan", padding=(0, 1)))
    # per-horizon
    t2 = Table(show_header=True, header_style="bold magenta", border_style="grey50", expand=True)
    for c in ("h", "n", "MAE log", "RMSE log", "MAE $", "RMSE $", "MAPE %", "dir.acc. %"):
        t2.add_column(c, justify="right")
    for ph in result.per_horizon:
        t2.add_row(
            f"{ph.horizon}", f"{ph.n:,}",
            f"{ph.mae_log:.5f}", f"{ph.rmse_log:.5f}",
            f"{ph.mae_price:,.4f}", f"{ph.rmse_price:,.4f}",
            f"{ph.mape:.3f}", f"{ph.directional_accuracy*100:.2f}",
        )
    tui.get_console().print(Panel(t2, title="per-horizon", border_style="cyan", padding=(0, 1)))

    if result.tradeability is not None:
        from . import tradeability as _td
        tui.section("VOL ANALYSIS" if _is_vol_mode(result) else "TRADEABILITY ANALYSIS")
        tui.get_console().print(_td.render_panels(result.tradeability, result.weighted_loss))


# =============================================================================
# Standalone entry point
# =============================================================================

def run_test(cfg=None, model_path: Optional[Path] = None) -> EvaluationResult:
    if cfg is None:
        cfg = utils.load_config()
    device = utils.select_device(str(cfg.section("training").req("device")))
    tui.section("TEST  -  load model & dataset")
    tui.info(f"device : {utils.device_label(device)}")

    if model_path is None:
        model_path = utils.resolve_run_path(cfg, str(cfg.section("training").section("paths").req("final_model_path")))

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
    model = QFEModel(cfg, n_symbols=len(symbols),
                     n_macro=len(macro_names), n_event_cols=2*len(event_names),
                     n_har_features=len(har_feature_names))
    n_params = utils.count_params(model)
    tui.info(f"model parameters : {utils.human_count_params(model)} ({n_params:,})")
    if not Path(model_path).exists():
        raise FileNotFoundError(f"final model not found at {model_path}")
    load_model_from_safetensors(model, Path(model_path), device)
    tui.ok(f"loaded weights from {model_path}")

    dataset = build_split_dataset(cfg, "test")
    tui.info(f"test samples (anchor × symbol) : {len(dataset):,}")

    result = evaluate(cfg, model, dataset, device, "test", show_tui=True,
                      title="TEST EVALUATION  ·  walking the test split")

    paths = cfg.section("test").section("paths")
    json_path = utils.resolve_run_path(cfg, str(paths.req("test_metrics_json")))
    md_path = utils.resolve_run_path(cfg, str(paths.req("test_report_path")))
    utils.write_json(json_path, result.to_dict())
    write_markdown_report(md_path, result, Path(model_path))
    tui.ok(f"wrote {json_path}")
    tui.ok(f"wrote {md_path}")
    render_final(result)
    return result


if __name__ == "__main__":
    run_test()
