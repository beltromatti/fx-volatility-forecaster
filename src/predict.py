"""
Inference module for the FX Volatility Forecaster  (v2: multi-asset).

Two roles:

    1. Library: exposes Predictor, the only object that ever calls
       model.forward(...). Both test.py and the live standalone
       prediction below import it, so a single forward implementation
       is shared across the project.
    2. Standalone: `python run.py predict [--symbol SYMBOL]`
        - figures out which 1h candle just closed,
        - downloads the last 7+ days of 5m/15m/30m/1h data for ALL
          configured symbols (in parallel),
        - aggregates each symbol to hourly wide rows, joins on the
          timestamp, builds the same per-symbol-normalised flat blocks
          used at training time,
        - runs the model and prints the 24 hourly forecasts for the
          requested target symbol (default from config.predict).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from safetensors.torch import load_file

from . import tui
from . import utils
from .utils import (
    HOUR_MS,
    SampleSpec,
    block_starts_for_window,
    compute_calendar_indices,
    floor_to_hour_utc,
    from_ms,
    load_config,
    normalise_window,
    repo_path,
    to_ms,
)
from .model import QFEModel


# =============================================================================
# Predictor
# =============================================================================

@dataclass
class PredictionPayload:
    target_symbol: str
    anchor_ts_ms: int
    anchor_price: float
    horizon_hours: int
    pred_log_returns: np.ndarray   # (H,)
    pred_prices: np.ndarray        # (H,)


class Predictor:
    """The single forward path. Used by test.py and predict.run_live_predict."""

    def __init__(self, model: QFEModel, device: torch.device, spec: SampleSpec):
        self.model = model
        self.device = device
        self.spec = spec

    @torch.no_grad()
    def predict_log_returns(
        self,
        blocks_flat: torch.Tensor,                       # (B, n_blocks, block_input_size)
        target_symbol_id: torch.Tensor,                  # (B,) long
        hour_of_day: Optional[torch.Tensor] = None,      # (B, n_blocks)
        day_of_week: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.model.eval()
        x = blocks_flat.to(self.device, non_blocking=True)
        sid = target_symbol_id.to(self.device, non_blocking=True)
        hod = hour_of_day.to(self.device, non_blocking=True) if hour_of_day is not None else None
        dow = day_of_week.to(self.device, non_blocking=True) if day_of_week is not None else None
        return self.model(x, target_symbol_id=sid, hour_of_day=hod, day_of_week=dow)

    @torch.no_grad()
    def predict_prices(
        self,
        blocks_flat: torch.Tensor,
        target_symbol_id: torch.Tensor,
        anchor_prices: torch.Tensor,
        hour_of_day: Optional[torch.Tensor] = None,
        day_of_week: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        log_ret = self.predict_log_returns(blocks_flat, target_symbol_id, hour_of_day, day_of_week)
        anchor = anchor_prices.to(self.device, non_blocking=True)
        return QFEModel.predictions_to_prices(log_ret, anchor)


def load_predictor(cfg, model_path: Optional[Path] = None,
                   device: Optional[torch.device] = None) -> Predictor:
    if device is None:
        device = utils.select_device(str(cfg.section("training").req("device")))
    if model_path is None:
        model_path = utils.resolve_run_path(cfg, str(cfg.section("predict").req("model_path")))

    symbols = list(cfg.section("data").req("symbols"))
    features = list(cfg.section("data").req("csv_columns_per_candle"))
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
    spec = utils.build_sample_spec(cfg.section("model"), symbols, features,
                                   macro_names=macro_names, event_names=event_names,
                                   har_feature_names=har_feature_names)

    model = QFEModel(cfg, n_symbols=len(symbols),
                     n_macro=len(macro_names), n_event_cols=2*len(event_names),
                     n_har_features=len(har_feature_names))
    if not Path(model_path).exists():
        raise FileNotFoundError(f"model file not found: {model_path}")
    state = load_file(str(model_path), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        tui.warn(f"missing keys: {missing[:6]}{'...' if len(missing)>6 else ''}")
    if unexpected:
        tui.warn(f"unexpected keys: {unexpected[:6]}{'...' if len(unexpected)>6 else ''}")
    model.to(device)
    tui.ok(f"loaded predictor : {utils.human_count_params(model)} params on {utils.device_label(device)}")
    return Predictor(model=model, device=device, spec=spec)


# =============================================================================
# Latest closed 1h candle (UTC)
# =============================================================================

def latest_closed_1h_start(now: Optional[datetime] = None) -> int:
    now = now or datetime.now(timezone.utc)
    floored = floor_to_hour_utc(now)
    last_closed_start = floored - timedelta(hours=1)
    return to_ms(last_closed_start)


# =============================================================================
# Live window assembly  (mirrors what data.py does, but for a single window)
# =============================================================================

def _assemble_live_wide_window(
    cfg, last_close_ms: int, spec: SampleSpec,
) -> tuple:
    """Download recent per-symbol candles + macro, aggregate, inner-join on
    hour, and return:
        (window_raw, window_hours)
    where:
        window_raw   : (n_blocks, n_symbols * per_symbol_block_width + n_macro)
                       float64, matching dataset.py / utils.normalise_window.
        window_hours : (n_blocks,) int64 — the REAL UTC ms timestamps of the
                       blocks (NOT clock-contiguous on forex; the sequence
                       represents the most recent n_blocks trading hours
                       where every symbol had full coverage).
    """
    from .data import fetch_recent_window, _forward_fill_macro_to_hourly
    n_blocks = spec.n_blocks
    per_sym_w = spec.per_symbol_block_width
    n_macro = spec.n_macro

    per_symbol, macro_dfs = fetch_recent_window(cfg, last_close_ms, n_blocks)

    # Hours common to all symbols
    common = per_symbol[spec.symbols[0]].timestamps_ms
    for s in spec.symbols[1:]:
        common = np.intersect1d(common, per_symbol[s].timestamps_ms)
    if common.shape[0] < n_blocks:
        raise RuntimeError(
            f"only {common.shape[0]} hours commonly covered, need {n_blocks} for one window"
        )
    if last_close_ms not in set(int(x) for x in common):
        raise RuntimeError(
            f"last closed 1h ({from_ms(last_close_ms)}) is not commonly covered by all symbols"
        )
    end_idx = int(np.searchsorted(common, last_close_ms, side="right"))
    start_idx = end_idx - n_blocks
    if start_idx < 0:
        raise RuntimeError("not enough recent common hours to fill the context window")
    window_hours = common[start_idx:end_idx]
    # We do NOT require clock contiguity here: forex live predictions made
    # right after market open contain weekend gaps in the context window.
    # The model accepts those — calendar embeddings are computed from the
    # real per-block timestamps below.

    out = np.zeros((n_blocks, len(spec.symbols) * per_sym_w + n_macro), dtype=np.float64)
    for i, sym in enumerate(spec.symbols):
        ts_s = per_symbol[sym].timestamps_ms
        rows_s = per_symbol[sym].rows
        idx = np.searchsorted(ts_s, window_hours)
        out[:, i * per_sym_w:(i + 1) * per_sym_w] = rows_s[idx]
    if n_macro:
        macro_block = _forward_fill_macro_to_hourly(macro_dfs, window_hours)
        if np.isnan(macro_block).any():
            raise RuntimeError("macro forward-fill produced NaN in live window — try again later")
        out[:, len(spec.symbols) * per_sym_w:] = macro_block
    return out, window_hours


# =============================================================================
# Standalone entry point
# =============================================================================

def run_live_predict(cfg=None, target_symbol: Optional[str] = None) -> PredictionPayload:
    if cfg is None:
        cfg = load_config()

    symbols = list(cfg.section("data").req("symbols"))
    features = list(cfg.section("data").req("csv_columns_per_candle"))
    macro_cfg = cfg.section("data").section("macro")
    macro_names = (
        [e["name"] for e in macro_cfg.req("series")]
        if bool(macro_cfg.req("enabled")) else []
    )
    spec = utils.build_sample_spec(cfg.section("model"), symbols, features,
                                   macro_names=macro_names)

    if target_symbol is None:
        target_symbol = str(cfg.section("predict").req("default_target_symbol"))
    if target_symbol not in symbols:
        raise ValueError(
            f"target_symbol '{target_symbol}' not in configured symbols {symbols}"
        )
    target_idx = symbols.index(target_symbol)

    tui.section(f"PREDICT  ·  live inference  ·  target = {target_symbol}")
    last_close_ms = latest_closed_1h_start()
    tui.info(f"latest closed 1h candle starts at  {from_ms(last_close_ms):%Y-%m-%d %H:%M UTC}")
    tui.info(f"context window  : {spec.context_hours} hours = {spec.n_blocks} blocks")
    tui.info(f"symbols         : {', '.join(symbols)}")

    # ---- 1) download + assemble live window ----
    started_dl = time.time()
    bar = tui.UnicodeBar(total=1, desc="download recent", width=44, unit="op")
    with tui.LiveScreen(refresh_per_second=int(cfg.section("logging").req("refresh_per_second"))) as live:
        live.update(Panel(bar.render(), title="downloading", border_style="cyan"))
        window_raw, window_hours = _assemble_live_wide_window(cfg, last_close_ms, spec)
        bar.update(1)
        live.update(Panel(bar.render(), title="downloading", border_style="cyan"))
    tui.ok(f"downloaded + assembled in {utils.fmt_seconds(time.time() - started_dl)}")

    # ---- 2) per-symbol normalisation -> flat blocks ----
    blocks_flat_np, anchor_per_sym = normalise_window(window_raw, spec)
    blocks_flat = torch.from_numpy(blocks_flat_np).unsqueeze(0)              # (1, 168, 950)
    anchor_price = float(anchor_per_sym[target_idx])
    # Calendar embeddings derived from REAL per-block timestamps so forex
    # weekend gaps inside the live context don't fake the wall clock.
    hod, dow = compute_calendar_indices(window_hours)
    hod_t = torch.from_numpy(hod).unsqueeze(0)
    dow_t = torch.from_numpy(dow).unsqueeze(0)
    sid_t = torch.tensor([target_idx], dtype=torch.long)

    tui.ok(f"window assembled.  anchor close({target_symbol}) = ${anchor_price:,.2f}")

    # ---- 3) load model and predict ----
    predictor = load_predictor(cfg)
    pred_log = predictor.predict_log_returns(
        blocks_flat, sid_t, hour_of_day=hod_t, day_of_week=dow_t
    ).cpu().numpy()[0]
    pred_prices = anchor_price * np.exp(pred_log)
    payload = PredictionPayload(
        target_symbol=target_symbol,
        anchor_ts_ms=last_close_ms,
        anchor_price=anchor_price,
        horizon_hours=spec.horizon_hours,
        pred_log_returns=pred_log,
        pred_prices=pred_prices,
    )

    # ---- 4) render + persist ----
    _render_prediction(payload)
    log_path = utils.resolve_run_path(cfg, str(cfg.section("predict").section("paths").req("predict_log_path")))
    utils.ensure_parent(log_path)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n=== {datetime.now(timezone.utc).isoformat()} ===\n")
        f.write(f"target={target_symbol}  anchor={from_ms(payload.anchor_ts_ms):%Y-%m-%d %H:%M UTC}  "
                f"anchor_price=${payload.anchor_price:,.2f}\n")
        for h in range(payload.horizon_hours):
            f.write(f"  h+{h+1:02d}  log_ret={payload.pred_log_returns[h]:+.6f}  "
                    f"price=${payload.pred_prices[h]:,.2f}\n")
    tui.ok(f"appended to {log_path}")
    return payload


def _render_prediction(p: PredictionPayload) -> None:
    t = Table(show_header=True, header_style="bold magenta", border_style="grey50", expand=True)
    for c in ("h+", "predicted log-return", "predicted price (USD)", "Δ vs anchor"):
        t.add_column(c, justify="right")
    for h in range(p.horizon_hours):
        delta = p.pred_prices[h] - p.anchor_price
        pct = delta / p.anchor_price * 100.0
        t.add_row(
            f"{h+1}",
            f"{p.pred_log_returns[h]:+.6f}",
            f"${p.pred_prices[h]:,.2f}",
            f"{delta:+,.2f}  ({pct:+.3f}%)",
        )
    tui.get_console().print(Panel(t,
        title=f"{p.target_symbol}  ·  24h forecast from "
              f"{from_ms(p.anchor_ts_ms):%Y-%m-%d %H:%M UTC}  ·  anchor=${p.anchor_price:,.2f}",
        border_style="cyan", padding=(0, 1)))
    sp = tui.sparkline(list(p.pred_prices), width=72)
    tui.get_console().print(Panel(
        Text(sp + f"   first=${p.pred_prices[0]:,.2f}   last=${p.pred_prices[-1]:,.2f}",
             style="bold green"),
        title="predicted price trajectory", border_style="grey50", padding=(0, 1),
    ))


if __name__ == "__main__":
    run_live_predict()
