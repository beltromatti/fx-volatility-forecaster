"""
Torch Dataset that turns the wide hourly CSV produced by src/data.py
into model-ready tensors.

A "sample" is one (anchor_hour, target_symbol) pair. For the anchor
hour H:
  - the input is the joint-market FLAT block tensor of the 168 1h
    blocks of [H-167h, H], where each block is the 950-scalar
    flattened vector of all N symbols' (12+4+2+1) sub-candles for
    that hour, normalised per symbol against ITS OWN anchor close
    (the 1h close of symbol s at hour H);
  - the target is a (horizon=24,) vector whose contents depend on
    cfg.model.output_head.target_type:
      "log_return"     -> signed log(close_{H+h}/anchor_close)
                          (direction prediction; v1..v5).
      "log_abs_return" -> log(|signed_log_return| + 1e-9)
                          (vol prediction in log-vol units; v6+).

Multi-asset training: every anchor is paired with every symbol, so
len(dataset) = n_valid_anchors * n_symbols. Combined with shuffle=True
this yields mixed-asset batches automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import utils
from .utils import (
    HOUR_MS,
    SampleSpec,
    block_starts_for_window,
    column_names,
    compute_calendar_indices,
    normalise_window,
)


@dataclass
class WideTable:
    timestamps_ms: np.ndarray   # (N,) int64
    values: np.ndarray          # (N, n_symbols * 95) float64, raw OHLCV
    spec: SampleSpec


def _load_wide_csv(path: Path, spec: SampleSpec, features: List[str]) -> WideTable:
    if not path.exists():
        raise FileNotFoundError(f"wide CSV not found: {path}  (run `python run.py data` first)")
    cols = column_names(list(spec.symbols), spec.candles_per_hour, list(features),
                        macro_names=list(spec.macro_names),
                        event_names=list(spec.event_names),
                        har_feature_names=list(spec.har_feature_names))
    df = pd.read_csv(path)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path} missing {len(missing)} columns (first: {missing[:3]}). "
            "config.yaml symbols / candles_per_hour / macro must match what was written."
        )
    df = df[cols]
    df["timestamp"] = df["timestamp"].astype(np.int64)
    for c in cols[1:]:
        df[c] = df[c].astype(np.float64)
    df.sort_values("timestamp", inplace=True, kind="mergesort")
    df.drop_duplicates(subset=["timestamp"], keep="last", inplace=True)
    df.reset_index(drop=True, inplace=True)
    ts = df["timestamp"].to_numpy(dtype=np.int64)
    vals = df[cols[1:]].to_numpy(dtype=np.float64)
    return WideTable(timestamps_ms=ts, values=vals, spec=spec)


def _valid_anchor_rows(timestamps_ms: np.ndarray, n_blocks: int, horizon: int) -> np.ndarray:
    """Row indices i such that rows [i-(n_blocks-1)..i+horizon] all exist
    in the table (= 168 + 24 consecutive WIDE ROWS, i.e. 168 + 24
    consecutive trading hours of joint-market data).

    NOTE on forex: the wide CSV does NOT have a clock-contiguous
    timestamp axis — weekend closures (Fri 22 → Sun 22 UTC) and any
    cross-symbol coverage gaps cause the timestamp diffs to jump from
    1h to 26+h. This is by design: every wide row IS one fully-covered
    business hour where every symbol traded. The model treats the 168
    blocks as 168 consecutive *trading* hours; the calendar embeddings
    (computed from each row's REAL timestamp, not from
    block_starts_for_window) tell the transformer the actual
    hour-of-day / day-of-week of each block, so session and weekday
    seasonality are still fully captured."""
    n = timestamps_ms.shape[0]
    if n < n_blocks + horizon:
        return np.empty((0,), dtype=np.int64)
    lo, hi = n_blocks - 1, n - horizon - 1
    if hi < lo:
        return np.empty((0,), dtype=np.int64)
    return np.arange(lo, hi + 1, dtype=np.int64)


_VOL_TARGET_EPS = 1e-9
_VALID_TARGET_TYPES = ("log_return", "log_abs_return")


class JointMarketDataset(Dataset):
    """One sample per (anchor_row, target_symbol_idx) pair."""

    def __init__(
        self, csv_path: Path, cfg, spec: SampleSpec, features: List[str],
        target_only_idx: Optional[int] = None,
    ):
        self.spec = spec
        self.features = list(features)
        self.csv_path = Path(csv_path)
        self._table = _load_wide_csv(self.csv_path, spec, self.features)

        self._anchor_rows = _valid_anchor_rows(
            self._table.timestamps_ms, spec.n_blocks, spec.horizon_hours
        )
        self._n_anchors = int(self._anchor_rows.shape[0])
        self._n_symbols = spec.n_symbols
        self._per_sym_width = spec.per_symbol_block_width   # 95
        # Single-target mode: every anchor produces ONE sample whose
        # target is symbol[target_only_idx]. None = mixed-asset mode.
        self._target_only_idx = target_only_idx
        # Target-type controls what the model regresses against:
        #   "log_return"     -> signed log(close_{H+h}/anchor)
        #   "log_abs_return" -> log(|signed_log_return| + eps), i.e. log-vol
        target_type = str(cfg.section("model").section("output_head").req("target_type"))
        if target_type not in _VALID_TARGET_TYPES:
            raise ValueError(f"model.output_head.target_type must be one of "
                             f"{_VALID_TARGET_TYPES}, got {target_type!r}")
        self._target_type = target_type
        # Index inside the 95-feature per-symbol block of the 1h close:
        cph = spec.candles_per_hour
        self._idx_1h_close = (cph["5m"] + cph["15m"] + cph["30m"]) * spec.features_per_candle \
            + self._features.index("c")
        self._idx_1h_volume = (cph["5m"] + cph["15m"] + cph["30m"]) * spec.features_per_candle \
            + self._features.index("v")

    @property
    def target_type(self) -> str:
        return self._target_type

    @property
    def _features(self) -> List[str]:
        return self.features

    @property
    def n_anchors(self) -> int:
        return self._n_anchors

    @property
    def target_only_idx(self) -> Optional[int]:
        return self._target_only_idx

    @property
    def anchor_timestamps_ms(self) -> np.ndarray:
        return self._table.timestamps_ms[self._anchor_rows]

    def __len__(self) -> int:
        if self._target_only_idx is not None:
            return self._n_anchors
        return self._n_anchors * self._n_symbols

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self._target_only_idx is not None:
            anchor_pos = idx
            target_sym = self._target_only_idx
        else:
            anchor_pos = idx // self._n_symbols
            target_sym = idx % self._n_symbols
        row = int(self._anchor_rows[anchor_pos])
        n_blocks = self.spec.n_blocks
        horizon = self.spec.horizon_hours

        # --- raw window (168, 950), per-symbol log-ratio normalisation ---
        window = self._table.values[row - n_blocks + 1: row + 1]
        anchor_ts_ms = int(self._table.timestamps_ms[row])
        blocks_flat, anchor_close_per_sym = normalise_window(window, self.spec)

        # --- future targets for the chosen target symbol ---
        future_rows = self._table.values[row + 1: row + 1 + horizon]
        target_close_col = target_sym * self._per_sym_width + self._idx_1h_close
        future_closes = future_rows[:, target_close_col]
        target_anchor = float(anchor_close_per_sym[target_sym])
        signed_log_ret = np.log(np.maximum(future_closes, 1e-12)
                                / max(target_anchor, 1e-12))
        if self._target_type == "log_abs_return":
            # Log-vol target: log(|signed_log_return| + eps) per horizon.
            # Distribution is roughly Gaussian per horizon (mean ~ -7.6 at h=1
            # to ~ -5.8 at h=24 for forex), MSE-friendly. eps prevents log(0)
            # in the rare exact-equal-close case.
            targets = np.log(np.abs(signed_log_ret) + _VOL_TARGET_EPS).astype(np.float32)
        else:
            targets = signed_log_ret.astype(np.float32)

        # --- Calendar indices ---
        # Use the REAL timestamps of the n_blocks rows in the window, NOT
        # block_starts_for_window (which assumes clock-contiguous +1h
        # blocks and would assign wrong hour-of-day / day-of-week to
        # forex blocks separated by weekend gaps).
        block_ts = self._table.timestamps_ms[row - n_blocks + 1: row + 1]
        hod, dow = compute_calendar_indices(block_ts)

        return {
            "blocks_flat": torch.from_numpy(blocks_flat),                  # (168, 950) float32
            "target": torch.from_numpy(targets),                            # (24,)
            "target_symbol_id": torch.tensor(int(target_sym), dtype=torch.long),
            "anchor_price": torch.tensor(target_anchor, dtype=torch.float32),
            "anchor_ts_ms": int(anchor_ts_ms),
            "hour_of_day": torch.from_numpy(hod),                           # (168,)
            "day_of_week": torch.from_numpy(dow),                           # (168,)
        }


# =============================================================================
# Collation
# =============================================================================

def collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Stack the per-sample dicts. Output shapes:
        blocks_flat       : (B, n_blocks, block_input_size)  float32
        target            : (B, H)
        target_symbol_id  : (B,)  long
        anchor_price      : (B,)
        anchor_ts_ms      : List[int]
        hour_of_day       : (B, n_blocks)
        day_of_week       : (B, n_blocks)
    """
    return {
        "blocks_flat": torch.stack([b["blocks_flat"] for b in batch], dim=0),
        "target": torch.stack([b["target"] for b in batch], dim=0),
        "target_symbol_id": torch.stack([b["target_symbol_id"] for b in batch], dim=0),
        "anchor_price": torch.stack([b["anchor_price"] for b in batch], dim=0),
        "anchor_ts_ms": [b["anchor_ts_ms"] for b in batch],
        "hour_of_day": torch.stack([b["hour_of_day"] for b in batch], dim=0),
        "day_of_week": torch.stack([b["day_of_week"] for b in batch], dim=0),
    }


# =============================================================================
# Convenience
# =============================================================================

def build_split_dataset(cfg, split_name: str) -> JointMarketDataset:
    from .data import resolve_paths
    paths = resolve_paths(cfg)
    path = paths.for_split(split_name)
    symbols = list(cfg.section("data").req("symbols"))
    features = list(cfg.section("data").req("csv_columns_per_candle"))
    macro_cfg = cfg.section("data").section("macro")
    macro_names = (
        [e["name"] for e in macro_cfg.req("series")]
        if bool(macro_cfg.req("enabled")) else []
    )
    event_names: List[str] = []
    try:
        ec = cfg.section("data").section("event_calendar")
        if bool(ec.req("enabled")):
            event_names = list(ec.req("events"))
    except Exception:
        pass
    har_feature_names: List[str] = []
    try:
        hf = cfg.section("data").section("har_features")
        if bool(hf.req("enabled")):
            har_feature_names = list(hf.req("feature_names"))
    except Exception:
        pass
    spec = utils.build_sample_spec(cfg.section("model"), symbols, features,
                                   macro_names=macro_names,
                                   event_names=event_names,
                                   har_feature_names=har_feature_names)
    target_only_sym = cfg.section("data").get("target_only_symbol", None)
    target_only_idx: Optional[int] = None
    if target_only_sym is not None:
        if target_only_sym not in symbols:
            raise ValueError(
                f"data.target_only_symbol='{target_only_sym}' is not in data.symbols={symbols}"
            )
        target_only_idx = symbols.index(target_only_sym)
    return JointMarketDataset(path, cfg, spec, features, target_only_idx=target_only_idx)
