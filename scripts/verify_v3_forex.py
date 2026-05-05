"""Comprehensive verification of v3 wide CSVs (forex + macro)."""
import sys, time, json
import numpy as np
import pandas as pd
from datetime import datetime, timezone

from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from src.utils import load_config, build_sample_spec, HOUR_MS, from_ms, horizon_weights
from src.data import resolve_paths
from src.dataset import build_split_dataset

cfg = load_config()
symbols = list(cfg.section('data').req('symbols'))
features = list(cfg.section('data').req('csv_columns_per_candle'))
macro_cfg = cfg.section('data').section('macro')
macro_names = [e['name'] for e in macro_cfg.req('series')] if bool(macro_cfg.req('enabled')) else []
spec = build_sample_spec(cfg.section('model'), symbols, features, macro_names=macro_names)
paths = resolve_paths(cfg)

PRICE_TOL = 1e-3
VOL_REL_TOL = 1e-6
VOL_ABS_TOL = 1e-4

print(f'expected wide width: 1 + {spec.ohlcv_block_width} OHLCV + {spec.n_macro} macro = {1 + spec.block_input_size}')
print(f'symbols ({spec.n_symbols}): {list(spec.symbols)}')
print(f'macro   ({spec.n_macro}): {list(spec.macro_names)}')
print()

total_anomalies = 0
all_results = {}

for split in ('train', 'validation', 'test'):
    p = paths.for_split(split)
    print(f'=== {split}  ({p.name}) ===')
    t0 = time.time()
    df = pd.read_csv(p)
    print(f'  read in {time.time()-t0:.2f}s   shape={df.shape}   file size={p.stat().st_size/1024/1024:.1f} MiB')

    # 1. Column count + order
    expected_w = 1 + spec.block_input_size
    assert df.shape[1] == expected_w, f'expected {expected_w} cols, got {df.shape[1]}'

    ts = df['timestamp'].to_numpy(dtype=np.int64)

    # 2. Timestamps
    diffs = np.diff(ts)
    non_mono = int(np.sum(diffs <= 0))
    misaligned = int(np.sum(ts % HOUR_MS != 0))
    dups = int(len(ts) - len(np.unique(ts)))
    gaps_inside = int(np.sum(diffs != HOUR_MS))
    print(f'  timestamps: non_mono={non_mono} misaligned={misaligned} dups={dups} gaps_inside={gaps_inside}')
    if non_mono or misaligned or dups: total_anomalies += non_mono + misaligned + dups

    # 3. OHLCV section
    ohlcv = df.iloc[:, 1:1+spec.ohlcv_block_width].to_numpy(dtype=np.float64)
    n_rows = ohlcv.shape[0]
    n_sym = spec.n_symbols
    arr4 = ohlcv.reshape(n_rows, n_sym, 19, 5)
    nans_o = int(np.isnan(ohlcv).sum())
    infs_o = int(np.isinf(ohlcv).sum())
    bad_pos = int((arr4[:,:,:,:4] <= 0).sum())
    bad_vol = int((arr4[:,:,:,4] < 0).sum())
    o, h, l, c = arr4[:,:,:,0], arr4[:,:,:,1], arr4[:,:,:,2], arr4[:,:,:,3]
    bad_hi = int((h < np.maximum.reduce([o,c,l])).sum())
    bad_lo = int((l > np.minimum.reduce([o,c,h])).sum())
    print(f'  OHLCV checks: NaN={nans_o} Inf={infs_o} non_pos_prices={bad_pos} '
          f'neg_vols={bad_vol} HLOC_bad_hi={bad_hi} HLOC_bad_lo={bad_lo}')
    total_anomalies += nans_o + infs_o + bad_pos + bad_vol + bad_hi + bad_lo

    # 4. Cross-tf consistency 5m -> 1h (full scan, vectorized)
    five = arr4[:,:,0:12,:]
    one = arr4[:,:,18,:]
    a_o = five[:,:,0,0]
    a_h = five[:,:,:,1].max(axis=2)
    a_l = five[:,:,:,2].min(axis=2)
    a_c = five[:,:,-1,3]
    a_v = five[:,:,:,4].sum(axis=2)
    bad_5m = int((
        (np.abs(one[:,:,0]-a_o) > PRICE_TOL) |
        (np.abs(one[:,:,1]-a_h) > PRICE_TOL) |
        (np.abs(one[:,:,2]-a_l) > PRICE_TOL) |
        (np.abs(one[:,:,3]-a_c) > PRICE_TOL) |
        (np.abs(one[:,:,4]-a_v) > np.maximum(VOL_ABS_TOL, VOL_REL_TOL*np.abs(one[:,:,4])))
    ).sum())
    # 15m -> 1h
    fif = arr4[:,:,12:16,:]
    bad_15 = int((
        (np.abs(one[:,:,0]-fif[:,:,0,0]) > PRICE_TOL) |
        (np.abs(one[:,:,1]-fif[:,:,:,1].max(axis=2)) > PRICE_TOL) |
        (np.abs(one[:,:,2]-fif[:,:,:,2].min(axis=2)) > PRICE_TOL) |
        (np.abs(one[:,:,3]-fif[:,:,-1,3]) > PRICE_TOL) |
        (np.abs(one[:,:,4]-fif[:,:,:,4].sum(axis=2)) > np.maximum(VOL_ABS_TOL, VOL_REL_TOL*np.abs(one[:,:,4])))
    ).sum())
    # 30m -> 1h
    thr = arr4[:,:,16:18,:]
    bad_30 = int((
        (np.abs(one[:,:,0]-thr[:,:,0,0]) > PRICE_TOL) |
        (np.abs(one[:,:,1]-thr[:,:,:,1].max(axis=2)) > PRICE_TOL) |
        (np.abs(one[:,:,2]-thr[:,:,:,2].min(axis=2)) > PRICE_TOL) |
        (np.abs(one[:,:,3]-thr[:,:,-1,3]) > PRICE_TOL) |
        (np.abs(one[:,:,4]-thr[:,:,:,4].sum(axis=2)) > np.maximum(VOL_ABS_TOL, VOL_REL_TOL*np.abs(one[:,:,4])))
    ).sum())
    print(f'  cross-tf agg ({n_rows*n_sym:,} candles each): 5m->1h={bad_5m}  15m->1h={bad_15}  30m->1h={bad_30}')
    total_anomalies += bad_5m + bad_15 + bad_30

    # 5. Macro section
    macro = df.iloc[:, 1+spec.ohlcv_block_width:].to_numpy(dtype=np.float64)
    nans_m = int(np.isnan(macro).sum())
    infs_m = int(np.isinf(macro).sum())
    print(f'  macro checks: NaN={nans_m} Inf={infs_m}')
    total_anomalies += nans_m + infs_m
    print(f'  macro values:')
    for j, name in enumerate(macro_names):
        v = macro[:, j]
        print(f'    {name:<6}  min={v.min():>10.3f}  max={v.max():>10.3f}  '
              f'last={v[-1]:>10.3f}  unique={len(np.unique(v))} (forward-fill -> daily granularity)')

    # 6. Per-symbol close range sanity
    per_sym_w = spec.per_symbol_block_width
    idx_1h_close = (12+4+2)*5 + features.index('c')   # 92
    print(f'  per-symbol 1h close range:')
    for i, sym in enumerate(symbols):
        col = 1 + i*per_sym_w + idx_1h_close
        cs = df.iloc[:, col].to_numpy()
        print(f'    {sym:<8}  min={cs.min():>9.5f}  max={cs.max():>9.5f}  last={cs[-1]:>9.5f}')

    # 7. Span + weekday distribution
    print(f'  span: {from_ms(int(ts[0])):%Y-%m-%d %H:%M} → {from_ms(int(ts[-1])):%Y-%m-%d %H:%M}'
          f'  (~{(ts[-1]-ts[0])/(HOUR_MS*24*365):.2f} years)')
    days_since_epoch = (ts // (3600 * 1000)) // 24
    dow = (days_since_epoch + 3) % 7   # Mon=0..Sun=6
    weekday_count = int(np.sum(dow < 5))
    weekend_count = int(np.sum(dow >= 5))
    pct_weekend = weekend_count / len(ts) * 100 if len(ts) else 0.0
    print(f'  weekday rows: {weekday_count:>7,d}   weekend rows: {weekend_count:>5,d}'
          f'   ({pct_weekend:.2f}% weekend — should be ~0% for forex)')
    if pct_weekend > 5.0:
        total_anomalies += weekend_count

    # 8. Dataset build + smoke
    t0 = time.time()
    ds = build_split_dataset(cfg, split)
    n_anchors = ds.n_anchors
    print(f'  dataset build: anchors={n_anchors:,}  total_samples={len(ds):,}  ({time.time()-t0:.2f}s)')
    if n_anchors:
        # spot-check first/middle/last samples
        import torch
        ok_all = True
        for idx in (0, n_anchors//2 * spec.n_symbols, len(ds)-1):
            s = ds[idx]
            if not (torch.isfinite(s['blocks_flat']).all().item() and torch.isfinite(s['target']).all().item()):
                ok_all = False
        print(f'  sample finiteness: {"OK" if ok_all else "FAIL"}')
        if not ok_all: total_anomalies += 1

    all_results[split] = {
        'rows': n_rows,
        'span': f"{from_ms(int(ts[0])):%Y-%m-%d} → {from_ms(int(ts[-1])):%Y-%m-%d}",
        'anchors': n_anchors,
        'samples': len(ds),
        'gaps_inside': gaps_inside,
    }

    print()

print(f'TOTAL ANOMALIES across splits: {total_anomalies}')
print()
print('==========  baselines (predict-zero weighted MSE)  ==========')
H = spec.horizon_hours
h_w = horizon_weights(cfg.section('training').section('loss'), H).numpy()
for split in ('train','validation','test'):
    ds = build_split_dataset(cfg, split)
    df_vals = ds._table.values
    anchor_rows = ds._anchor_rows
    n_anchors = anchor_rows.shape[0]
    if n_anchors == 0: continue
    n_sym = spec.n_symbols
    per_sym_w = spec.per_symbol_block_width
    idx_close = (12+4+2)*5 + features.index('c')
    overall_per_h = np.zeros(H)
    rows = []
    for s_idx, sym in enumerate(symbols):
        ccol = s_idx * per_sym_w + idx_close
        ac = df_vals[anchor_rows, ccol].astype(np.float64)
        per_h = np.zeros(H)
        for h in range(H):
            fc = df_vals[anchor_rows + 1 + h, ccol].astype(np.float64)
            t = np.log(fc / ac)
            per_h[h] = float((t**2).mean())
        baseline = float((per_h * h_w).sum())
        rmse_h1 = float(np.sqrt(per_h[0])) * 100
        rmse_h24 = float(np.sqrt(per_h[-1])) * 100
        rows.append((sym, baseline, rmse_h1, rmse_h24))
        overall_per_h += per_h
    overall_baseline = float((overall_per_h / n_sym * h_w).sum())
    print(f'\n=== {split} ({n_anchors:,} anchors) ===')
    print(f'  {"symbol":<10}  {"baseline":>12}  {"~|move|h=1":>12}  {"~|move|h=24":>12}')
    for sym, b, r1, r24 in rows:
        print(f'  {sym:<10}  {b:>12.6f}  {r1:>11.3f}%  {r24:>11.3f}%')
    print(f'  {"AVERAGE":<10}  {overall_baseline:>12.6f}  ← reference for mixed-asset val/test loss')

print()
print('==========  summary  ==========')
print(json.dumps(all_results, indent=2))
print(f'\nTOTAL ANOMALIES: {total_anomalies}')
print('PIPELINE READY FOR TRAINING' if total_anomalies == 0 else 'ANOMALIES PRESENT — investigate before training')
