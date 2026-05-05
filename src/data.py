"""
Data pipeline for the FX Volatility Forecaster  (v3: forex + macro).

Orchestrates two provider-based data sources:
    1. forex multi-scale OHLCV (5m, 15m, 30m, 1h) per symbol via the
       configured forex_provider (default: DukascopyProvider — free,
       no login, M1 bi5 archives going back to 2003);
    2. macro daily series (DXY, gold, oil, VIX, S&P, US10Y) via the
       configured macro_provider (default: YFinanceProvider).

For every UTC hour H in which all forex symbols have a complete set of
intra-hour candles AND the 5m → 1h aggregate is OHLCV-consistent, emits
ONE wide row containing:
    - timestamp_ms
    - per-symbol OHLCV of every intra-hour candle  (10 * 19 * 5 = 950 cols)
    - per-macro most-recent daily close ≤ H        (n_macro cols)

Wide CSVs are split by date and written to:
    data/train/train.csv
    data/validation/validation.csv
    data/test/test.csv

A custom Rich-based TUI (no preset progress bars) shows live progress
per symbol during the forex download, plus a separate macro stage.

Public surface:
    run_pipeline(cfg)             - synchronous orchestrator
    DataPaths                     - resolved CSV paths
    resolve_paths(cfg)            - same
    fetch_recent_window(cfg, ...) - shared by predict.py
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.console import Group

from . import tui
from . import utils
from .utils import (
    HOUR_MS,
    column_names,
    ensure_parent,
    from_ms,
    load_config,
    parse_iso_date_utc,
    repo_path,
    to_ms,
)
from .providers import DukascopyProvider, HistDataProvider, YFinanceProvider
from .providers.dukascopy import _DayProgress
from .providers.base import FetchSpec


# =============================================================================
# Resolved paths
# =============================================================================

@dataclass(frozen=True)
class DataPaths:
    train: Path
    validation: Path
    test: Path

    def for_split(self, name: str) -> Path:
        return {"train": self.train, "validation": self.validation, "test": self.test}[name]


def resolve_paths(cfg) -> DataPaths:
    p = cfg.section("data").section("paths")
    return DataPaths(
        train=repo_path(str(p.req("train_csv"))),
        validation=repo_path(str(p.req("validation_csv"))),
        test=repo_path(str(p.req("test_csv"))),
    )


# =============================================================================
# Provider construction (driven by config)
# =============================================================================

def build_forex_provider(cfg) -> "object":
    name = str(cfg.section("data").req("forex_provider")).lower()
    if name == "dukascopy":
        d = cfg.section("data").section("dukascopy")
        return DukascopyProvider(
            max_concurrent=int(d.req("parallel_workers")),
            timeout_s=int(d.req("request_timeout_s")),
            retries=int(d.req("retry_attempts")),
            backoff_base=float(d.req("retry_backoff_s")),
            rate_limit_per_minute=int(d.req("rate_limit_per_minute")),
        )
    if name == "histdata":
        d = cfg.section("data").section("histdata")
        return HistDataProvider(
            max_concurrent=int(d.req("parallel_workers")),
            timeout_s=int(d.req("request_timeout_s")),
            retries=int(d.req("retry_attempts")),
        )
    raise ValueError(f"unknown forex_provider {name!r} (supported: dukascopy, histdata)")


def build_macro_provider(cfg) -> "object":
    pname = str(cfg.section("data").req("macro_provider")).lower()
    if pname == "yfinance":
        return YFinanceProvider(max_concurrent=4)
    raise ValueError(f"unknown macro_provider {pname!r} (supported: yfinance)")


# =============================================================================
# Per-symbol forex aggregation: M1 → multi-scale → hourly wide rows
# =============================================================================

# Tolerances for cross-tf OHLCV consistency check (5m → 1h aggregate).
_PRICE_TOL = 1e-3       # absolute
_VOL_REL_TOL = 1e-6
_VOL_ABS_TOL = 1e-4


@dataclass
class HourlyRows:
    """Per-symbol hourly aggregated rows ready to be merged across symbols.

    Each entry = (hour_start_ms, list of 95 raw OHLCV scalars in the v2 layout:
      12 5m + 4 15m + 2 30m + 1 1h candles, each as o,h,l,c,v).
    """
    timestamps_ms: np.ndarray            # (N,) int64 hour-aligned
    rows: np.ndarray                     # (N, 95) float64


def _aggregate_symbol_hourly(
    candles: Dict[str, pd.DataFrame],
    cph: Dict[str, int],
    feature_names: List[str],
) -> HourlyRows:
    """Take per-timeframe candles for ONE symbol and produce the 95-column
    hourly wide layout for every hour H where:
      - every timeframe has exactly cph[tf] candles inside H,
      - the 5m → 1h aggregate matches the raw 1h within tolerance.

    Output is sorted by hour_start_ms ascending.
    """
    n_features = len(feature_names)
    f_idx = {f: feature_names.index(f) for f in ("o", "h", "l", "c", "v")}

    df_1h = candles["1h"]
    # only consider hours that exist in the 1h series
    h_starts = df_1h["timestamp"].to_numpy(dtype=np.int64)
    h_starts = h_starts[h_starts % HOUR_MS == 0]

    # quick lookup: timestamp -> row index, per timeframe
    tf_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for tf in cph.keys():
        df = candles[tf]
        ts = df["timestamp"].to_numpy(dtype=np.int64)
        vals = df[["open", "high", "low", "close", "volume"]].to_numpy(dtype=np.float64)
        # values must be in our feature order [o,h,l,c,v]
        # which matches df columns; remap if feature_names order differs.
        # Build (N,5) in feature_names order:
        if feature_names != ["o", "h", "l", "c", "v"]:
            ordered = np.empty_like(vals)
            for i, fn in enumerate(feature_names):
                src_col = ["open", "high", "low", "close", "volume"][["o", "h", "l", "c", "v"].index(fn)]
                ordered[:, i] = df[src_col].to_numpy(dtype=np.float64)
            vals = ordered
        tf_data[tf] = (ts, vals)

    keep_rows: List[np.ndarray] = []
    keep_ts: List[int] = []
    per_block_width = sum(cph.values()) * n_features

    for H in h_starts:
        # gather expected sub-candles for each timeframe inside hour [H, H+1h)
        gathered: Dict[str, np.ndarray] = {}
        ok = True
        for tf, n_expected in cph.items():
            ts, vals = tf_data[tf]
            tf_ms = HOUR_MS // n_expected if n_expected > 1 else HOUR_MS
            # binary search for the slice
            lo = np.searchsorted(ts, H, side="left")
            hi = np.searchsorted(ts, H + HOUR_MS, side="left")
            if hi - lo != n_expected:
                ok = False
                break
            sub = vals[lo:hi]
            # also require sub-candle timestamps to be exactly aligned
            expected = H + np.arange(n_expected) * tf_ms
            if not np.array_equal(ts[lo:hi], expected):
                ok = False
                break
            gathered[tf] = sub
        if not ok:
            continue

        # 5m → 1h aggregate consistency check
        five = gathered["5m"]
        one = gathered["1h"][0]
        agg_o = five[0, f_idx["o"]]
        agg_h = five[:, f_idx["h"]].max()
        agg_l = five[:, f_idx["l"]].min()
        agg_c = five[-1, f_idx["c"]]
        agg_v = five[:, f_idx["v"]].sum()
        if (abs(one[f_idx["o"]] - agg_o) > _PRICE_TOL or
            abs(one[f_idx["h"]] - agg_h) > _PRICE_TOL or
            abs(one[f_idx["l"]] - agg_l) > _PRICE_TOL or
            abs(one[f_idx["c"]] - agg_c) > _PRICE_TOL or
            abs(one[f_idx["v"]] - agg_v) > max(_VOL_ABS_TOL, _VOL_REL_TOL * abs(one[f_idx["v"]]))):
            continue

        # OHLC sanity: high≥max(O,L,C), low≤min(O,H,C) per candle
        bad = False
        for tf, sub in gathered.items():
            o = sub[:, f_idx["o"]]; h = sub[:, f_idx["h"]]; l = sub[:, f_idx["l"]]; c = sub[:, f_idx["c"]]
            if np.any(h < np.maximum.reduce([o, c, l])) or np.any(l > np.minimum.reduce([o, c, h])):
                bad = True; break
        if bad:
            continue

        # flatten in canonical layout: 5m candles, 15m, 30m, 1h
        flat = np.empty(per_block_width, dtype=np.float64)
        offset = 0
        for tf in cph.keys():
            n = cph[tf]
            piece = gathered[tf]
            flat[offset:offset + n * n_features] = piece.reshape(-1)
            offset += n * n_features
        keep_rows.append(flat)
        keep_ts.append(int(H))

    if not keep_rows:
        return HourlyRows(timestamps_ms=np.empty(0, dtype=np.int64),
                          rows=np.empty((0, per_block_width), dtype=np.float64))
    return HourlyRows(
        timestamps_ms=np.array(keep_ts, dtype=np.int64),
        rows=np.stack(keep_rows, axis=0),
    )


# =============================================================================
# Macro forward-fill onto hourly grid
# =============================================================================

def _forward_fill_macro_to_hourly(
    macro_dfs: Dict[str, pd.DataFrame],
    hourly_grid_ms: np.ndarray,
) -> np.ndarray:
    """For every hour in hourly_grid_ms, take the most-recent macro close
    available at or before that hour. Daily granularity → forward-filled.

    Returns: (N_hours, n_macro_series) float64 in the order of macro_dfs keys.
    """
    n_hours = hourly_grid_ms.shape[0]
    n_macro = len(macro_dfs)
    out = np.full((n_hours, n_macro), np.nan, dtype=np.float64)
    for j, (name, df) in enumerate(macro_dfs.items()):
        if df.empty:
            continue
        ts = df["timestamp"].to_numpy(dtype=np.int64)
        cls = df["close"].to_numpy(dtype=np.float64)
        # find rightmost ts ≤ hourly_grid_ms[i]
        idx = np.searchsorted(ts, hourly_grid_ms, side="right") - 1
        valid = idx >= 0
        out[valid, j] = cls[idx[valid]]
    return out


# =============================================================================
# Per-symbol TUI state
# =============================================================================

@dataclass
class SymState:
    symbol: str
    days_total: int = 0
    days_done: int = 0
    bytes_downloaded: int = 0
    candles_collected: int = 0
    started_at: float = field(default_factory=time.time)
    last_t: float = field(default_factory=time.time)
    rate_ema: float = 0.0
    status: str = "queued"
    hourly_rows: int = 0
    error: Optional[str] = None


def _render_forex(cfg, states: Dict[str, SymState], started_at: float) -> Layout:
    cfg_data = cfg.section("data")
    elapsed = time.time() - started_at
    total_days = sum(s.days_total for s in states.values())
    done_days = sum(s.days_done for s in states.values())
    total_bytes = sum(s.bytes_downloaded for s in states.values())
    total_candles = sum(s.candles_collected for s in states.values())
    overall = (done_days / total_days * 100.0) if total_days else 0.0

    header = tui.kv_table(
        f"FOREX  ·  {cfg_data.req('forex_provider')}  ·  {len(states)} symbols",
        [
            ("range",       f"{cfg_data.req('start_date')}  →  {cfg_data.req('end_date')}"),
            ("workers/sym", str(cfg_data.section('dukascopy').req('parallel_workers'))),
            ("rate cap",    f"{cfg_data.section('dukascopy').req('rate_limit_per_minute')} req/min"),
            ("elapsed",     utils.fmt_seconds(elapsed)),
            ("overall",     f"{done_days}/{total_days} days ({overall:5.1f}%)"),
            ("collected",   f"{total_candles:,} M1 candles  ·  {total_bytes/1024/1024:.1f} MiB"),
        ],
    )

    rows = []
    for sym, st in states.items():
        bar = tui.UnicodeBar(total=max(1, st.days_total), desc=f"{sym:<8}",
                             width=44, unit="day")
        bar.current = st.days_done
        bar.last_n = st.days_done
        bar.rate_ema = st.rate_ema
        meta = Text()
        meta.append(f"   status={st.status:<11}", style="grey70")
        meta.append(f"  M1 candles={st.candles_collected:>9,d}", style="white")
        meta.append(f"  bytes={st.bytes_downloaded/1024/1024:6.2f} MiB", style="white")
        if st.hourly_rows:
            meta.append(f"  hourly_rows={st.hourly_rows:>5,d}", style="cyan")
        if st.error:
            meta.append(f"  ERR={st.error}", style="bold red")
        rows.append(Group(bar.render(), meta))

    bars_panel = Panel(
        Group(*rows) if rows else Text("(no symbols)"),
        title="per-symbol progress", border_style="cyan", padding=(0, 1),
    )

    layout = Layout()
    layout.split_column(
        Layout(header, name="header", size=11),
        Layout(bars_panel, name="bars"),
    )
    return layout


# =============================================================================
# Main async orchestrator
# =============================================================================

async def _download_and_aggregate_forex(cfg) -> Tuple[Dict[str, HourlyRows], Dict[str, SymState]]:
    cfg_data = cfg.section("data")
    cfg_logging = cfg.section("logging")

    symbols = list(cfg_data.req("symbols"))
    timeframes = list(cfg_data.req("timeframes"))
    feature_names = list(cfg_data.req("csv_columns_per_candle"))
    cph = {k: int(v) for k, v in cfg.section("model").section("candles_per_hour").items()}

    start_ms = to_ms(parse_iso_date_utc(str(cfg_data.req("start_date"))))
    end_ms = to_ms(parse_iso_date_utc(str(cfg_data.req("end_date"))))

    states: Dict[str, SymState] = {s: SymState(symbol=s) for s in symbols}
    out: Dict[str, HourlyRows] = {}

    provider = build_forex_provider(cfg)
    started_at = time.time()
    refresh_hz = int(cfg_logging.req("refresh_per_second"))

    async def per_symbol(sym: str) -> None:
        st = states[sym]
        prog = _DayProgress(symbol=sym)
        try:
            tf_dfs = await provider.fetch_all_timeframes(
                sym, timeframes, start_ms, end_ms, progress=prog,
            )
            # mirror Dukascopy progress into our SymState for the TUI
            st.days_total = prog.days_total
            st.days_done = prog.days_done
            st.bytes_downloaded = prog.bytes_downloaded
            st.candles_collected = prog.candles_collected
            st.status = "aggregating"
            hourly = _aggregate_symbol_hourly(tf_dfs, cph, feature_names)
            st.hourly_rows = int(hourly.timestamps_ms.shape[0])
            out[sym] = hourly
            st.status = "done"
        except Exception as e:
            st.error = f"{type(e).__name__}: {e}"
            st.status = "error"
            raise

    # Launch all symbol downloads in parallel.
    tasks = [asyncio.create_task(per_symbol(s)) for s in symbols]

    with tui.LiveScreen(refresh_per_second=refresh_hz) as live:
        while not all(t.done() for t in tasks):
            now = time.time()
            for st in states.values():
                if st.days_total > 0:
                    st.rate_ema = st.days_done / max(1e-6, now - started_at)
            live.update(_render_forex(cfg, states, started_at))
            await asyncio.sleep(1.0 / refresh_hz)
        live.update(_render_forex(cfg, states, started_at))

    # bubble up any error
    for t in tasks:
        if t.exception() is not None:
            raise t.exception()

    await provider.close()
    return out, states


async def _download_macro(cfg) -> Dict[str, pd.DataFrame]:
    cfg_data = cfg.section("data")
    if not bool(cfg_data.section("macro").req("enabled")):
        return {}
    series_list = list(cfg_data.section("macro").req("series"))
    start_ms = to_ms(parse_iso_date_utc(str(cfg_data.req("start_date"))))
    # Add ~7 days margin to ensure forward-fill has values from day 1.
    start_ms_padded = start_ms - 7 * 24 * HOUR_MS
    end_ms = to_ms(parse_iso_date_utc(str(cfg_data.req("end_date"))))

    provider = build_macro_provider(cfg)

    out: Dict[str, pd.DataFrame] = {}
    tui.section("MACRO  -  yfinance daily series")
    for entry in series_list:
        ticker = entry["ticker"]
        name = entry["name"]
        try:
            df = await provider.fetch_ohlcv(FetchSpec(
                symbol=ticker, timeframe="1d", start_ms=start_ms_padded, end_ms=end_ms,
            ))
            out[name] = df
            first = from_ms(int(df["timestamp"].iloc[0]))
            last = from_ms(int(df["timestamp"].iloc[-1]))
            tui.ok(f"  {name:<6} ({ticker:<10})  rows={len(df):>5,d}  "
                   f"[{first:%Y-%m-%d} → {last:%Y-%m-%d}]")
        except Exception as e:
            tui.err(f"  {name:<6} ({ticker:<10})  FAILED: {type(e).__name__}: {e}")
            raise
    await provider.close()
    return out


# =============================================================================
# Cross-symbol intersection + macro merge + split + write
# =============================================================================

def _months_to_ms(months: int) -> int:
    return months * 30 * 24 * HOUR_MS


def _build_wide_table(
    per_symbol: Dict[str, HourlyRows],
    symbols: List[str],
    macro_dfs: Dict[str, pd.DataFrame],
    event_names: Optional[List[str]] = None,
    event_max_hours: int = 720,
    har_target_symbol: Optional[str] = None,
    har_windows_hours: Optional[List[int]] = None,
    cph: Optional[Dict[str, int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Intersect per-symbol hour timestamps and build the wide value matrix.

    Returns:
        ts_inter   : (N,) int64 sorted hour timestamps (intersection)
        wide_vals  : (N, n_sym*95 + n_macro + 2*n_events + n_har) float64
    """
    if not per_symbol:
        return np.empty(0, dtype=np.int64), np.empty((0, 0), dtype=np.float64)
    common: Optional[np.ndarray] = None
    for sym in symbols:
        ts = per_symbol[sym].timestamps_ms
        common = ts if common is None else np.intersect1d(common, ts, assume_unique=True)
    common = common if common is not None else np.empty(0, dtype=np.int64)

    per_sym_w = next(iter(per_symbol.values())).rows.shape[1]
    n_macro = len(macro_dfs)
    n_events = len(event_names) if event_names else 0
    n_event_cols = 2 * n_events
    n_har = len(har_windows_hours) if har_windows_hours else 0

    wide = np.empty(
        (common.shape[0], len(symbols) * per_sym_w + n_macro + n_event_cols + n_har),
        dtype=np.float64,
    )
    for i, sym in enumerate(symbols):
        ts = per_symbol[sym].timestamps_ms
        idx = np.searchsorted(ts, common)
        wide[:, i * per_sym_w:(i + 1) * per_sym_w] = per_symbol[sym].rows[idx]

    if n_macro:
        macro_block = _forward_fill_macro_to_hourly(macro_dfs, common)
        valid = ~np.isnan(macro_block).any(axis=1)
        wide = wide[valid]
        common = common[valid]
        wide[:, len(symbols) * per_sym_w:len(symbols) * per_sym_w + n_macro] = macro_block[valid]

    if n_events:
        from .event_calendar import distances_to_event
        ev_block = np.empty((common.shape[0], n_event_cols), dtype=np.float64)
        for k, ev in enumerate(event_names):
            to_next, since_last = distances_to_event(ev, common, event_max_hours)
            ev_block[:, 2 * k] = to_next
            ev_block[:, 2 * k + 1] = since_last
        wide[:, len(symbols) * per_sym_w + n_macro:
                len(symbols) * per_sym_w + n_macro + n_event_cols] = ev_block

    if n_har:
        if har_target_symbol is None or cph is None:
            raise ValueError("HAR features: har_target_symbol and cph must be provided")
        if har_target_symbol not in symbols:
            raise ValueError(
                f"har_features.target_symbol {har_target_symbol!r} not in symbols {symbols}"
            )
        # Find EUR/USD-equivalent 1h close column inside the target symbol's per-symbol block.
        # Per-symbol layout: 5m (cph['5m']*5) + 15m + 30m + 1h. 'c' is index 3 in features.
        sym_i = symbols.index(har_target_symbol)
        # features always = ['o','h','l','c','v'] in this project
        FEATURES_PER_CANDLE = 5
        offset_in_sym = (cph['5m'] + cph['15m'] + cph['30m']) * FEATURES_PER_CANDLE + 3
        close_col = sym_i * per_sym_w + offset_in_sym
        closes = wide[:, close_col]
        log_ret = np.diff(np.log(np.maximum(closes, 1e-12)), prepend=0.0)
        har_block = np.empty((common.shape[0], n_har), dtype=np.float64)
        for k, w in enumerate(har_windows_hours):
            min_periods = max(2, w // 4)
            s = pd.Series(log_ret).rolling(w, min_periods=min_periods).std()
            rv_ann = s.values * np.sqrt(8760.0)
            har_block[:, k] = np.log(np.maximum(rv_ann, 1e-9))
        # Backfill any leading NaNs (rows where rolling window has insufficient history)
        for k in range(n_har):
            col = har_block[:, k]
            nan_mask = np.isnan(col)
            if nan_mask.any():
                if (~nan_mask).any():
                    first_valid = int(np.argmax(~nan_mask))
                    col[:first_valid] = col[first_valid]
                else:
                    col[:] = 0.0
        wide[:, len(symbols) * per_sym_w + n_macro + n_event_cols:] = har_block

    return common, wide


def _split_and_write(
    cfg, ts: np.ndarray, vals: np.ndarray,
    macro_names: List[str],
    event_names: Optional[List[str]] = None,
    har_feature_names: Optional[List[str]] = None,
) -> None:
    cfg_data = cfg.section("data")
    cph = {k: int(v) for k, v in cfg.section("model").section("candles_per_hour").items()}
    feature_names = list(cfg_data.req("csv_columns_per_candle"))
    symbols = list(cfg_data.req("symbols"))
    cols = column_names(symbols, cph, feature_names,
                        macro_names=macro_names, event_names=event_names,
                        har_feature_names=har_feature_names)

    splits = cfg_data.section("splits")
    test_months = int(splits.req("test_months"))
    val_months = int(splits.req("validation_months"))

    if ts.size == 0:
        raise RuntimeError("no rows survived cross-symbol intersection + macro merge")

    edge_ms = int(ts[-1])
    test_start_ms = edge_ms - _months_to_ms(test_months)
    val_start_ms = test_start_ms - _months_to_ms(val_months)

    i_val = int(np.searchsorted(ts, val_start_ms, side="left"))
    i_test = int(np.searchsorted(ts, test_start_ms, side="left"))

    paths = resolve_paths(cfg)
    for p in (paths.train, paths.validation, paths.test):
        ensure_parent(p)

    def _write(path: Path, ts_slice: np.ndarray, vals_slice: np.ndarray) -> int:
        if ts_slice.size == 0:
            df = pd.DataFrame(columns=cols)
        else:
            data = np.empty((ts_slice.shape[0], len(cols)), dtype=np.float64)
            data[:, 0] = ts_slice
            data[:, 1:] = vals_slice
            df = pd.DataFrame(data, columns=cols)
            df["timestamp"] = df["timestamp"].astype(np.int64)
        df.to_csv(path, index=False)
        return df.shape[0]

    n_tr = _write(paths.train, ts[:i_val], vals[:i_val])
    n_va = _write(paths.validation, ts[i_val:i_test], vals[i_val:i_test])
    n_te = _write(paths.test, ts[i_test:], vals[i_test:])

    table = Table(show_header=True, header_style="bold magenta", border_style="grey50", expand=True)
    for c in ("split", "rows", "first hour (UTC)", "last hour (UTC)"):
        table.add_column(c, justify="right")
    if n_tr:
        table.add_row("train", f"{n_tr:,}", f"{from_ms(int(ts[0])):%Y-%m-%d %H:%M}",
                      f"{from_ms(int(ts[i_val-1])):%Y-%m-%d %H:%M}")
    if n_va:
        table.add_row("validation", f"{n_va:,}", f"{from_ms(int(ts[i_val])):%Y-%m-%d %H:%M}",
                      f"{from_ms(int(ts[i_test-1])):%Y-%m-%d %H:%M}")
    if n_te:
        table.add_row("test", f"{n_te:,}", f"{from_ms(int(ts[i_test])):%Y-%m-%d %H:%M}",
                      f"{from_ms(int(ts[-1])):%Y-%m-%d %H:%M}")
    tui.section("split summary")
    tui.get_console().print(Panel(table, border_style="cyan", padding=(0, 1)))
    tui.ok(
        f"val_start = {from_ms(val_start_ms):%Y-%m-%d %H:%M}   "
        f"test_start = {from_ms(test_start_ms):%Y-%m-%d %H:%M}   "
        f"edge = {from_ms(edge_ms):%Y-%m-%d %H:%M}"
    )


# =============================================================================
# Public entry point
# =============================================================================

def run_pipeline(cfg=None) -> DataPaths:
    if cfg is None:
        cfg = load_config()

    provider_name = str(cfg.section("data").req("forex_provider"))
    tui.section(f"STAGE 1 / 3  -  forex multi-scale download ({provider_name})")
    per_symbol, _ = asyncio.run(_download_and_aggregate_forex(cfg))
    for sym, hr in per_symbol.items():
        tui.ok(f"  {sym:<8}  hourly rows = {int(hr.timestamps_ms.shape[0]):,}")

    macro_dfs: Dict[str, pd.DataFrame] = {}
    if bool(cfg.section("data").section("macro").req("enabled")):
        macro_dfs = asyncio.run(_download_macro(cfg))

    tui.section("STAGE 2 / 3  -  cross-symbol intersection + macro + event merge")
    symbols = list(cfg.section("data").req("symbols"))
    cfg_data = cfg.section("data")
    macro_names = [e["name"] for e in cfg_data.section("macro").req("series")] \
                  if bool(cfg_data.section("macro").req("enabled")) else []
    event_names: List[str] = []
    event_max_hours = 720
    try:
        ec = cfg_data.section("event_calendar")
        if bool(ec.req("enabled")):
            event_names = list(ec.req("events"))
            event_max_hours = int(ec.req("max_hours"))
    except Exception:
        pass
    har_target_symbol: Optional[str] = None
    har_windows_hours: Optional[List[int]] = None
    har_feature_names: List[str] = []
    try:
        hf = cfg_data.section("har_features")
        if bool(hf.req("enabled")):
            har_target_symbol = str(hf.req("target_symbol"))
            har_windows_hours = list(hf.req("windows_hours"))
            har_feature_names = list(hf.req("feature_names"))
            if len(har_windows_hours) != len(har_feature_names):
                raise ValueError("har_features.windows_hours and feature_names must align in length")
    except KeyError:
        pass
    cph = {k: int(v) for k, v in cfg.section("model").section("candles_per_hour").items()}
    ts, vals = _build_wide_table(per_symbol, symbols, macro_dfs,
                                 event_names=event_names,
                                 event_max_hours=event_max_hours,
                                 har_target_symbol=har_target_symbol,
                                 har_windows_hours=har_windows_hours,
                                 cph=cph)
    n_event_cols = 2 * len(event_names)
    n_har = len(har_feature_names)
    tui.ok(f"  joint hourly rows = {ts.size:,}   "
           f"wide width = {vals.shape[1]} ( = {len(symbols)*95} OHLCV "
           f"+ {len(macro_names)} macro + {n_event_cols} event "
           f"+ {n_har} har )")

    tui.section("STAGE 3 / 3  -  split & write CSVs")
    _split_and_write(cfg, ts, vals, macro_names, event_names=event_names,
                     har_feature_names=har_feature_names)

    tui.ok("data pipeline finished.")
    return resolve_paths(cfg)


# =============================================================================
# Live fetch for predict.py — last 7 days + macro forward-fill
# =============================================================================

async def _fetch_recent_async(cfg, last_close_ms: int, n_blocks: int) -> Tuple[Dict[str, HourlyRows], Dict[str, pd.DataFrame]]:
    cfg_data = cfg.section("data")
    timeframes = list(cfg_data.req("timeframes"))
    cph = {k: int(v) for k, v in cfg.section("model").section("candles_per_hour").items()}
    feature_names = list(cfg_data.req("csv_columns_per_candle"))
    symbols = list(cfg_data.req("symbols"))
    margin = 50  # safety margin in M1 candles

    end_ms = last_close_ms + HOUR_MS              # exclusive end (include last block)
    start_ms = end_ms - n_blocks * HOUR_MS - margin * 60_000

    provider = build_forex_provider(cfg)
    per_symbol: Dict[str, HourlyRows] = {}
    for sym in symbols:
        tf_dfs = await provider.fetch_all_timeframes(sym, timeframes, start_ms, end_ms)
        per_symbol[sym] = _aggregate_symbol_hourly(tf_dfs, cph, feature_names)
    await provider.close()

    macro_dfs: Dict[str, pd.DataFrame] = {}
    if bool(cfg_data.section("macro").req("enabled")):
        macro_dfs = await _download_macro(cfg)
    return per_symbol, macro_dfs


def fetch_recent_window(cfg, last_close_ms: int, n_blocks: int):
    """Returns (per_symbol, macro_dfs). Used by predict.py."""
    return asyncio.run(_fetch_recent_async(cfg, last_close_ms, n_blocks))
