"""
Shared utilities for the FX Volatility Forecaster  (v2: multi-asset).

Everything that lives here is a primitive used by more than one of the
top-level scripts (data, model, train, test, predict): config loading,
device selection, normalization, project paths, calendar derivation,
wide-row column generation.

Hard rule of the project: NOTHING is hardcoded. The single source of
truth is config.yaml at the repo root. Every function below either
receives the relevant slice of config, or fails loudly if a key is
missing.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import yaml


# =============================================================================
# Project layout
# =============================================================================

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG_PATH: Path = REPO_ROOT / "config.yaml"


def repo_path(rel: str) -> Path:
    return (REPO_ROOT / rel).resolve()


def experiment_name(cfg) -> str:
    """experiment.name from config (per-run subdir token). Falls back
    to 'default' for legacy configs that lack the section."""
    try:
        return str(cfg.section("experiment").req("name"))
    except Exception:
        return "default"


def resolve_run_path(cfg, template: str) -> Path:
    """Resolve a path template that may contain '{name}' → experiment.name."""
    return repo_path(template.format(name=experiment_name(cfg)))


def ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_parent(path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# =============================================================================
# Config loader
# =============================================================================

class _Cfg(dict):
    """A dict that raises a clear error when a missing key is accessed."""

    def req(self, key: str) -> Any:
        if key not in self:
            raise KeyError(
                f"Missing required config key '{key}'. "
                f"Available keys here: {sorted(self.keys())}"
            )
        return self[key]

    def section(self, key: str) -> "_Cfg":
        v = self.req(key)
        if not isinstance(v, dict):
            raise TypeError(
                f"Config key '{key}' must be a mapping, got {type(v).__name__}"
            )
        return _Cfg(v)


def load_config(path: Optional[Path] = None) -> _Cfg:
    p = Path(path) if path else CONFIG_PATH
    if not p.exists():
        raise FileNotFoundError(f"config.yaml not found at {p}")
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"config.yaml must be a mapping at the top level")
    cfg = _Cfg(raw)
    for section in ("data", "model", "training", "test", "predict", "logging"):
        cfg.section(section)
    return cfg


# =============================================================================
# Determinism
# =============================================================================

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# Device selection
# =============================================================================

def select_device(preference: str) -> torch.device:
    pref = (preference or "auto").lower()
    if pref == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("training.device='cuda' but CUDA is not available")
    if pref == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("training.device='mps' but MPS is not available")
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        return torch.device("cuda")
    if pref == "mps":
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_label(dev: torch.device) -> str:
    if dev.type == "cuda":
        try:
            return f"cuda:{torch.cuda.current_device()}/{torch.cuda.get_device_name()}"
        except Exception:
            return "cuda"
    return dev.type


# =============================================================================
# Time helpers (Binance gives us millisecond UTC timestamps)
# =============================================================================

MS_PER_MIN = 60_000
HOUR_MS = 60 * MS_PER_MIN
TIMEFRAME_MS: Dict[str, int] = {
    "5m":  5  * MS_PER_MIN,
    "15m": 15 * MS_PER_MIN,
    "30m": 30 * MS_PER_MIN,
    "1h":  60 * MS_PER_MIN,
}


def parse_iso_date_utc(date_str: str) -> datetime:
    return datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def to_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def from_ms(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)


def floor_to_hour_utc(dt: datetime) -> datetime:
    return dt.replace(minute=0, second=0, microsecond=0)


# =============================================================================
# Wide-row column generation (the schema of train/val/test CSVs)
# =============================================================================

def column_names(
    symbols: List[str],
    cph: Dict[str, int],
    features: List[str],
    macro_names: Optional[List[str]] = None,
    event_names: Optional[List[str]] = None,
    har_feature_names: Optional[List[str]] = None,
) -> List[str]:
    """Return the ordered list of column names for the wide hourly CSV.

    Layout (deterministic):
        timestamp,
        SYM1_5m_0_o, ..., SYM1_5m_11_v,         (12 candles * 5 feats)
        SYM1_15m_0_o, ..., SYM1_15m_3_v,        ( 4 * 5)
        SYM1_30m_0_o, ..., SYM1_30m_1_v,        ( 2 * 5)
        SYM1_1h_o,  ...,  SYM1_1h_v,            ( 1 * 5)
        SYM2_...                                (next symbol)
        ...
        macro_<name1>, ..., macro_<nameM>       (one daily close per macro)
        event_<ev1>_to_next_h, event_<ev1>_since_last_h, ...  (2 per event)
        har_<name1>, ..., har_<nameH>           (one log-vol per HAR window)
    """
    cols = ["timestamp"]
    for sym in symbols:
        for tf in cph.keys():
            n = cph[tf]
            for i in range(n):
                if n == 1:
                    for f in features:
                        cols.append(f"{sym}_{tf}_{f}")
                else:
                    for f in features:
                        cols.append(f"{sym}_{tf}_{i}_{f}")
    if macro_names:
        for name in macro_names:
            cols.append(f"macro_{name}")
    if event_names:
        for ev in event_names:
            cols.append(f"event_{ev}_to_next_h")
            cols.append(f"event_{ev}_since_last_h")
    if har_feature_names:
        for name in har_feature_names:
            cols.append(f"har_{name}")
    return cols


def block_input_size(n_symbols: int, cph: Dict[str, int], n_features: int) -> int:
    """Number of scalar inputs flowing into the per-block encoder = the
    flat input size = N_symbols * sum(cph) * features_per_candle."""
    return n_symbols * sum(cph.values()) * n_features


def per_symbol_slice_offsets(symbols: List[str], cph: Dict[str, int], n_features: int) -> Dict[str, slice]:
    """Map each symbol to the slice of the (per-block) flat vector that
    corresponds to its (cph_total * n_features) features. Used for
    per-symbol log-ratio normalization at sample-build time."""
    out: Dict[str, slice] = {}
    width = sum(cph.values()) * n_features
    for i, s in enumerate(symbols):
        out[s] = slice(i * width, (i + 1) * width)
    return out


def per_symbol_close_indices(symbols: List[str], cph: Dict[str, int], n_features: int,
                             features: List[str]) -> Dict[str, int]:
    """Index (in the per-block flat vector) of the 1h close column of
    each symbol. Used to derive per-symbol anchor prices."""
    width = sum(cph.values()) * n_features
    # within one symbol, the layout is: 5m candles, 15m, 30m, 1h
    # so the 1h section starts at offset = (12+4+2)*5 = 90
    # and within the 1h block, the close index is features.index('c')
    offset_within_sym = (cph["5m"] + cph["15m"] + cph["30m"]) * n_features + features.index("c")
    return {s: i * width + offset_within_sym for i, s in enumerate(symbols)}


# =============================================================================
# Calendar
# =============================================================================

def block_starts_for_window(last_block_start_ms: int, n_blocks: int) -> np.ndarray:
    """Oldest-first array of UTC ms timestamps for the n_blocks 1h blocks
    of a single window ending at last_block_start_ms (inclusive)."""
    return np.array([
        last_block_start_ms - (n_blocks - 1 - i) * HOUR_MS
        for i in range(n_blocks)
    ], dtype=np.int64)


def compute_calendar_indices(block_ts_ms: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(hour_of_day, day_of_week) where day-of-week is Mon=0..Sun=6.
    Unix epoch was a Thursday => weekday = (days_since_epoch + 3) % 7."""
    ts = np.asarray(block_ts_ms, dtype=np.int64)
    hours_since_epoch = ts // (3600 * 1000)
    hour_of_day = (hours_since_epoch % 24).astype(np.int64)
    days_since_epoch = hours_since_epoch // 24
    day_of_week = ((days_since_epoch + 3) % 7).astype(np.int64)
    return hour_of_day, day_of_week


# =============================================================================
# Loss horizon weighting
# =============================================================================

def horizon_weights(cfg_loss: _Cfg, horizon: int) -> torch.Tensor:
    mode = str(cfg_loss.req("horizon_weighting")).lower()
    w_max = float(cfg_loss.req("weight_max"))
    w_min = float(cfg_loss.req("weight_min"))
    if mode == "linear":
        hs = torch.linspace(0.0, 1.0, steps=horizon)
        w = w_max + (w_min - w_max) * hs
    elif mode == "exponential":
        decay = float(cfg_loss.req("exponential_decay"))
        ks = torch.arange(horizon, dtype=torch.float32)
        w = torch.pow(torch.tensor(decay), ks)
        w = w * (w_max / w[0])
        w = torch.clamp(w, min=w_min)
    else:
        raise ValueError(f"unknown horizon_weighting '{mode}'")
    return w


# =============================================================================
# Misc
# =============================================================================

def human_count_params(model: torch.nn.Module) -> str:
    n = sum(p.numel() for p in model.parameters())
    if n >= 1_000_000_000:
        return f"{n/1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n/1e6:.2f}M"
    if n >= 1_000:
        return f"{n/1e3:.2f}K"
    return f"{n}"


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def fmt_seconds(s: float) -> str:
    s = max(0.0, float(s))
    h = int(s // 3600); s -= h * 3600
    m = int(s // 60);   s -= m * 60
    if h:
        return f"{h:d}h{m:02d}m{int(s):02d}s"
    if m:
        return f"{m:d}m{int(s):02d}s"
    return f"{s:.1f}s"


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# =============================================================================
# Sample geometry derived from config.model
# =============================================================================

@dataclass(frozen=True)
class SampleSpec:
    symbols: Tuple[str, ...]
    timeframes: Tuple[str, ...]
    candles_per_hour: Dict[str, int]
    context_hours: int
    horizon_hours: int
    features_per_candle: int
    feature_names: Tuple[str, ...]
    macro_names: Tuple[str, ...] = ()
    event_names: Tuple[str, ...] = ()    # 2 columns per event (to_next, since_last)
    har_feature_names: Tuple[str, ...] = ()  # 1 column per HAR window (log-vol)

    @property
    def n_blocks(self) -> int:
        return self.context_hours

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    @property
    def n_macro(self) -> int:
        return len(self.macro_names)

    @property
    def n_event_cols(self) -> int:
        return len(self.event_names) * 2

    @property
    def n_har_features(self) -> int:
        return len(self.har_feature_names)

    @property
    def candles_per_block(self) -> int:
        return sum(self.candles_per_hour[tf] for tf in self.timeframes)

    @property
    def per_symbol_block_width(self) -> int:
        return self.candles_per_block * self.features_per_candle

    @property
    def ohlcv_block_width(self) -> int:
        """Per-block width of the OHLCV-only portion (= n_symbols * per_symbol)."""
        return self.n_symbols * self.per_symbol_block_width

    @property
    def block_input_size(self) -> int:
        """Total per-block input width fed to the encoder
        = OHLCV (per_sym × n_sym) + macro + event + HAR features."""
        return (self.ohlcv_block_width + self.n_macro
                + self.n_event_cols + self.n_har_features)


def build_sample_spec(
    cfg_model: _Cfg,
    symbols: List[str],
    features: List[str],
    macro_names: Optional[List[str]] = None,
    event_names: Optional[List[str]] = None,
    har_feature_names: Optional[List[str]] = None,
) -> SampleSpec:
    cph = cfg_model.section("candles_per_hour")
    return SampleSpec(
        symbols=tuple(symbols),
        timeframes=tuple(cfg_model.req("candles_per_hour").keys()),
        candles_per_hour={k: int(v) for k, v in cph.items()},
        context_hours=int(cfg_model.req("context_days")) * int(cfg_model.req("hours_per_day")),
        horizon_hours=int(cfg_model.req("prediction_horizon_hours")),
        features_per_candle=int(cfg_model.req("features_per_candle")),
        feature_names=tuple(features),
        macro_names=tuple(macro_names or ()),
        event_names=tuple(event_names or ()),
        har_feature_names=tuple(har_feature_names or ()),
    )


# =============================================================================
# Per-symbol log-ratio normalisation of a (n_blocks, 950) raw window
# =============================================================================
#
# Shared by dataset.JointMarketDataset.__getitem__ and predict.run_live_predict
# so training and inference have byte-for-byte identical input pre-processing.
# =============================================================================

def normalise_window(window_raw: np.ndarray, spec: SampleSpec) -> Tuple[np.ndarray, np.ndarray]:
    """Apply per-block normalisation to a raw window.

    Args:
        window_raw : (n_blocks, ohlcv_width [+ n_macro] [+ n_event_cols] [+ n_har_features]) float64
                     Layout matches `column_names`:
                       cols 0:ohlcv_width                       -> per-symbol OHLCV
                       cols ohlcv:ohlcv+n_macro                -> macro daily closes
                       cols ohlcv+n_macro:+n_event             -> event distance hours
                       cols ...+n_event:+n_har                 -> HAR log-vol features
        spec       : SampleSpec
    Returns:
        blocks_flat            : (n_blocks, block_input_size) float32, normalised
        anchor_close_per_sym   : (n_symbols,) float64, last 1h close per symbol
                                 (needed to recover absolute prices at inference)

    Normalisation choices:
      - OHLCV (per symbol): log-ratio vs the symbol's last 1h close in the
        window. Scale-invariant across BTC's 3 orders of magnitude AND
        forex's tight ranges.
      - Volume (per symbol): log1p centred against the median log1p volume
        of the symbol's 1h candles in the window.
      - Macro (per series): log-ratio vs the macro's last value in the window
        (analogous to OHLCV anchor normalisation).
      - Event distances: divided by 720 (max_hours upper bound) to land in
        [0, 1]. Already in physical units (hours), no log needed.
      - HAR features: already log-vol in pipeline (log of annualised RV), so
        normalise against the anchor block's HAR value (delta-from-anchor),
        same shape as macro normalisation.
    """
    n_blocks = spec.n_blocks
    n_sym = spec.n_symbols
    n_can = spec.candles_per_block
    feats = spec.features_per_candle
    per_sym = spec.per_symbol_block_width
    n_macro = spec.n_macro
    n_event = spec.n_event_cols
    n_har = spec.n_har_features

    cph = spec.candles_per_hour
    feat_names = list(spec.feature_names)
    idx_1h_close = (cph["5m"] + cph["15m"] + cph["30m"]) * feats + feat_names.index("c")
    ohlc_idx = [feat_names.index(x) for x in ("o", "h", "l", "c")]
    v_idx = feat_names.index("v")

    ohlcv_width = spec.ohlcv_block_width
    ohlcv_raw = window_raw[:, :ohlcv_width]
    off = ohlcv_width
    macro_raw = window_raw[:, off:off + n_macro] if n_macro else None
    off += n_macro
    event_raw = window_raw[:, off:off + n_event] if n_event else None
    off += n_event
    har_raw = window_raw[:, off:off + n_har] if n_har else None

    anchor_close_per_sym = ohlcv_raw[-1, np.arange(n_sym) * per_sym + idx_1h_close]
    anchor_close_per_sym = np.maximum(anchor_close_per_sym, 1e-12)

    b4 = ohlcv_raw.reshape(n_blocks, n_sym, n_can, feats).astype(np.float32, copy=True)
    anchor_ps = anchor_close_per_sym.astype(np.float32)
    b4[:, :, :, ohlc_idx] = np.log(
        np.maximum(b4[:, :, :, ohlc_idx], 1e-12) / anchor_ps[None, :, None, None]
    )
    sym_1h_vols = b4[:, :, n_can - 1, v_idx]
    log1p_ref = np.median(np.log1p(np.maximum(sym_1h_vols, 0.0)), axis=0)
    b4[:, :, :, v_idx] = np.log1p(np.maximum(b4[:, :, :, v_idx], 0.0)) - log1p_ref[None, :, None]
    blocks_ohlcv = b4.reshape(n_blocks, ohlcv_width)

    parts = [blocks_ohlcv]
    if n_macro and macro_raw is not None:
        anchor_macro = np.maximum(macro_raw[-1].astype(np.float64), 1e-12)
        macro_norm = np.log(
            np.maximum(macro_raw.astype(np.float32), 1e-12) /
            anchor_macro[None, :].astype(np.float32)
        )
        parts.append(macro_norm.astype(np.float32))
    if n_event and event_raw is not None:
        # event distances are non-negative hours, max ~720. Scale to [0, 1].
        events_norm = (event_raw.astype(np.float32) / 720.0).clip(0.0, 1.0)
        parts.append(events_norm)
    if n_har and har_raw is not None:
        # HAR features are already log-vol (log of annualised RV).
        # Normalise as delta from anchor block's HAR value (analogous to macro
        # anchor normalisation): each block's value relative to the anchor's.
        anchor_har = har_raw[-1].astype(np.float32)
        har_norm = (har_raw.astype(np.float32) - anchor_har[None, :])
        parts.append(har_norm)

    blocks_flat = np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
    return blocks_flat, anchor_close_per_sym
