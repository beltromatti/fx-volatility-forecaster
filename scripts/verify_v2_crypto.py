"""Comprehensive verification of the multi-asset wide CSVs."""
import sys
import time
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from src.utils import (
    load_config, build_sample_spec, column_names, HOUR_MS, TIMEFRAME_MS, from_ms,
)
from src.data import resolve_paths

cfg = load_config()
symbols = list(cfg.section('data').req('symbols'))
features = list(cfg.section('data').req('csv_columns_per_candle'))
spec = build_sample_spec(cfg.section('model'), symbols, features)
paths = resolve_paths(cfg)
cph = spec.candles_per_hour
n_features = spec.features_per_candle
per_sym_w = sum(cph.values()) * n_features  # 95
print(f'symbols: {symbols}')
print(f'expected columns per row: 1 + {len(symbols)} * {per_sym_w} = {1 + len(symbols) * per_sym_w}')
print()

# Within each symbol's 95 columns, the layout is:
#   5m candles 0..11 (60 cols)
#   15m candles 0..3 (20 cols)
#   30m candles 0..1 (10 cols)
#   1h candle (5 cols)
# Within one timeframe, each candle occupies 5 columns (o, h, l, c, v).
def offset_in_sym(tf, candle_idx, feat_idx):
    base = 0
    for tf2 in ('5m','15m','30m','1h'):
        if tf2 == tf:
            return base + candle_idx * n_features + feat_idx
        base += cph[tf2] * n_features
    raise ValueError(tf)

# Indices we need across the verification:
fi = {f: features.index(f) for f in ('o','h','l','c','v')}

PRICE_TOL = 1e-3
VOL_REL_TOL = 1e-6
VOL_ABS_TOL = 1e-4

total_anomalies = 0
for split in ('train','validation','test'):
    p = paths.for_split(split)
    print(f'=== {split}  ({p.name}) ===')
    t0 = time.time()
    df = pd.read_csv(p)
    print(f'  read in {time.time()-t0:.2f}s   shape={df.shape}   file size={p.stat().st_size/1024/1024:.1f} MiB')

    # 1. Column count and order
    expected_cols = column_names(symbols, cph, features)
    if list(df.columns) != expected_cols:
        diff_first = [(a,b) for a,b in zip(df.columns, expected_cols) if a!=b][:5]
        print(f'  ! COLUMN ORDER MISMATCH ({diff_first})')
        total_anomalies += 1

    ts = df['timestamp'].to_numpy(dtype=np.int64)

    # 2. Timestamps: monotonic, hour-aligned, no dups, no gaps inside the file
    diffs = np.diff(ts)
    non_mono = int(np.sum(diffs <= 0))
    misaligned = int(np.sum(ts % HOUR_MS != 0))
    dups = int(len(ts) - len(np.unique(ts)))
    gaps = int(np.sum(diffs != HOUR_MS))
    print(f'  timestamp checks: non-mono={non_mono}  misaligned={misaligned}  dups={dups}  gaps_inside={gaps}')
    if non_mono or misaligned or dups:
        total_anomalies += non_mono + misaligned + dups
    # gaps inside the wide CSV are EXPECTED (we drop hours where any symbol
    # had bad coverage), they're not an anomaly per se; but let's report.

    # 3. NaN / Inf / non-positive prices / negative volumes (per symbol per tf)
    arr = df.iloc[:, 1:].to_numpy(dtype=np.float64)
    n_rows = arr.shape[0]
    nans = int(np.isnan(arr).sum())
    infs = int(np.isinf(arr).sum())
    print(f'  numerical checks: NaN={nans}  Inf={infs}')
    if nans or infs:
        total_anomalies += nans + infs

    # Reshape to (n_rows, n_sym, 19, 5) for vectorized HLOC checks
    n_sym = len(symbols)
    n_can = sum(cph.values())  # 19
    arr4 = arr.reshape(n_rows, n_sym, n_can, n_features)
    # OHLC must be > 0
    ohlc_cols = [fi['o'], fi['h'], fi['l'], fi['c']]
    bad_pos_prices = int((arr4[:, :, :, ohlc_cols] <= 0).sum())
    bad_neg_vol = int((arr4[:, :, :, fi['v']] < 0).sum())
    print(f'  positivity: non-positive_prices={bad_pos_prices}  negative_volumes={bad_neg_vol}')
    if bad_pos_prices or bad_neg_vol:
        total_anomalies += bad_pos_prices + bad_neg_vol

    # 4. HLOC consistency per candle: high>=max(o,c,l), low<=min(o,c,h)
    o = arr4[:, :, :, fi['o']]
    h = arr4[:, :, :, fi['h']]
    l = arr4[:, :, :, fi['l']]
    c = arr4[:, :, :, fi['c']]
    bad_hi = int(np.sum(h < np.maximum.reduce([o, c, l])))
    bad_lo = int(np.sum(l > np.minimum.reduce([o, c, h])))
    print(f'  HLOC consistency: bad_high={bad_hi}  bad_low={bad_lo}')
    if bad_hi or bad_lo:
        total_anomalies += bad_hi + bad_lo

    # 5. CROSS-TF OHLCV CONSISTENCY per symbol per row (5m -> 1h aggregate)
    # Layout reminder (within a symbol's 19 candles): 0..11 are 5m, 12..15 are 15m,
    # 16..17 are 30m, 18 is 1h.
    arr5 = arr4[:, :, 0:12, :]      # (n_rows, n_sym, 12, 5)
    arr1 = arr4[:, :, 18, :]         # (n_rows, n_sym, 5)
    a_o = arr5[:, :, 0, fi['o']]
    a_h = arr5[:, :, :, fi['h']].max(axis=2)
    a_l = arr5[:, :, :, fi['l']].min(axis=2)
    a_c = arr5[:, :, -1, fi['c']]
    a_v = arr5[:, :, :, fi['v']].sum(axis=2)
    h1_o = arr1[:, :, fi['o']]
    h1_h = arr1[:, :, fi['h']]
    h1_l = arr1[:, :, fi['l']]
    h1_c = arr1[:, :, fi['c']]
    h1_v = arr1[:, :, fi['v']]
    bad_5m_to_1h = int((
        (np.abs(h1_o - a_o) > PRICE_TOL) |
        (np.abs(h1_h - a_h) > PRICE_TOL) |
        (np.abs(h1_l - a_l) > PRICE_TOL) |
        (np.abs(h1_c - a_c) > PRICE_TOL) |
        (np.abs(h1_v - a_v) > np.maximum(VOL_ABS_TOL, VOL_REL_TOL * np.abs(h1_v)))
    ).sum())
    print(f'  5m -> 1h aggregate consistency: bad rows×symbols = {bad_5m_to_1h}  '
          f'(out of {n_rows*n_sym:,})')
    if bad_5m_to_1h:
        total_anomalies += bad_5m_to_1h

    # 6. 15m -> 1h cross-check
    arr15 = arr4[:, :, 12:16, :]
    a_o15 = arr15[:, :, 0, fi['o']]
    a_h15 = arr15[:, :, :, fi['h']].max(axis=2)
    a_l15 = arr15[:, :, :, fi['l']].min(axis=2)
    a_c15 = arr15[:, :, -1, fi['c']]
    a_v15 = arr15[:, :, :, fi['v']].sum(axis=2)
    bad_15m_to_1h = int((
        (np.abs(h1_o - a_o15) > PRICE_TOL) |
        (np.abs(h1_h - a_h15) > PRICE_TOL) |
        (np.abs(h1_l - a_l15) > PRICE_TOL) |
        (np.abs(h1_c - a_c15) > PRICE_TOL) |
        (np.abs(h1_v - a_v15) > np.maximum(VOL_ABS_TOL, VOL_REL_TOL * np.abs(h1_v)))
    ).sum())
    print(f'  15m -> 1h aggregate consistency: bad rows×symbols = {bad_15m_to_1h}')
    if bad_15m_to_1h:
        total_anomalies += bad_15m_to_1h

    # 7. 30m -> 1h cross-check
    arr30 = arr4[:, :, 16:18, :]
    a_o30 = arr30[:, :, 0, fi['o']]
    a_h30 = arr30[:, :, :, fi['h']].max(axis=2)
    a_l30 = arr30[:, :, :, fi['l']].min(axis=2)
    a_c30 = arr30[:, :, -1, fi['c']]
    a_v30 = arr30[:, :, :, fi['v']].sum(axis=2)
    bad_30m_to_1h = int((
        (np.abs(h1_o - a_o30) > PRICE_TOL) |
        (np.abs(h1_h - a_h30) > PRICE_TOL) |
        (np.abs(h1_l - a_l30) > PRICE_TOL) |
        (np.abs(h1_c - a_c30) > PRICE_TOL) |
        (np.abs(h1_v - a_v30) > np.maximum(VOL_ABS_TOL, VOL_REL_TOL * np.abs(h1_v)))
    ).sum())
    print(f'  30m -> 1h aggregate consistency: bad rows×symbols = {bad_30m_to_1h}')
    if bad_30m_to_1h:
        total_anomalies += bad_30m_to_1h

    # 8. Range coverage
    print(f'  span: {from_ms(int(ts[0])):%Y-%m-%d %H:%M} → {from_ms(int(ts[-1])):%Y-%m-%d %H:%M}')

    # 9. Per-symbol close price range sanity (must be in plausible USDT range)
    print(f'  per-symbol 1h close ranges:')
    for i, sym in enumerate(symbols):
        c_col = i * per_sym_w + offset_in_sym('1h', 0, fi['c'])
        cs = df.iloc[:, 1 + c_col].to_numpy()
        print(f'    {sym:<10}  min=${cs.min():>14,.4f}  max=${cs.max():>14,.4f}  '
              f'last=${cs[-1]:>14,.4f}')

    print()

print(f'TOTAL ANOMALIES across splits: {total_anomalies}')
