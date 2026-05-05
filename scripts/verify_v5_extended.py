"""Verify v5 wide CSV outputs (forex + extended macro + event distances)."""
import sys, time
import numpy as np
import pandas as pd
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from src.utils import load_config, build_sample_spec, HOUR_MS, from_ms, horizon_weights
from src.data import resolve_paths
from src.dataset import build_split_dataset

cfg = load_config()
symbols = list(cfg.section('data').req('symbols'))
features = list(cfg.section('data').req('csv_columns_per_candle'))
macro_names = [e['name'] for e in cfg.section('data').section('macro').req('series')]
event_names = list(cfg.section('data').section('event_calendar').req('events'))
spec = build_sample_spec(cfg.section('model'), symbols, features,
                        macro_names=macro_names, event_names=event_names)
paths = resolve_paths(cfg)
H = spec.horizon_hours

print(f'expected wide width: 1 + {spec.ohlcv_block_width} OHLCV + {spec.n_macro} macro + {spec.n_event_cols} event = {1 + spec.block_input_size}')
print(f'symbols: {symbols}')
print(f'macro:   {macro_names}')
print(f'events:  {event_names}')
print()

PRICE_TOL = 1e-3; VOL_REL_TOL = 1e-6; VOL_ABS_TOL = 1e-4
total_anomalies = 0

for split in ('train','validation','test'):
    p = paths.for_split(split)
    print(f'=== {split}  ({p.name}) ===')
    t0 = time.time()
    df = pd.read_csv(p)
    print(f'  shape={df.shape}  size={p.stat().st_size/1024/1024:.1f} MiB  read={time.time()-t0:.2f}s')
    expected_w = 1 + spec.block_input_size
    if df.shape[1] != expected_w:
        print(f'  ! shape mismatch: expected {expected_w} cols, got {df.shape[1]}')
        total_anomalies += 1

    ts = df['timestamp'].to_numpy(dtype=np.int64)
    diffs = np.diff(ts)
    print(f'  ts: non_mono={int(np.sum(diffs<=0))}  misaligned={int(np.sum(ts%HOUR_MS!=0))}  '
          f'gaps={int(np.sum(diffs!=HOUR_MS))}')

    # OHLCV section
    ohlcv = df.iloc[:, 1:1+spec.ohlcv_block_width].to_numpy(dtype=np.float64)
    n_rows = ohlcv.shape[0]
    arr4 = ohlcv.reshape(n_rows, spec.n_symbols, 19, 5)
    nans_o = int(np.isnan(ohlcv).sum())
    bad_pos = int((arr4[:,:,:,:4] <= 0).sum())
    bad_vol = int((arr4[:,:,:,4] < 0).sum())
    o,h,l,c = arr4[:,:,:,0], arr4[:,:,:,1], arr4[:,:,:,2], arr4[:,:,:,3]
    bad_hi = int((h < np.maximum.reduce([o,c,l])).sum())
    bad_lo = int((l > np.minimum.reduce([o,c,h])).sum())
    print(f'  OHLCV: NaN={nans_o} non_pos={bad_pos} neg_vol={bad_vol} HLOC_bad={bad_hi+bad_lo}')
    total_anomalies += nans_o + bad_pos + bad_vol + bad_hi + bad_lo

    # 5m -> 1h cross-tf
    five = arr4[:,:,0:12,:]; one = arr4[:,:,18,:]
    bad_5m = int((
        (np.abs(one[:,:,0]-five[:,:,0,0]) > PRICE_TOL) |
        (np.abs(one[:,:,1]-five[:,:,:,1].max(axis=2)) > PRICE_TOL) |
        (np.abs(one[:,:,2]-five[:,:,:,2].min(axis=2)) > PRICE_TOL) |
        (np.abs(one[:,:,3]-five[:,:,-1,3]) > PRICE_TOL) |
        (np.abs(one[:,:,4]-five[:,:,:,4].sum(axis=2)) > np.maximum(VOL_ABS_TOL, VOL_REL_TOL*np.abs(one[:,:,4])))
    ).sum())
    print(f'  cross-tf 5m->1h: bad={bad_5m}')
    total_anomalies += bad_5m

    # Macro section
    macro = df.iloc[:, 1+spec.ohlcv_block_width:1+spec.ohlcv_block_width+spec.n_macro].to_numpy(dtype=np.float64)
    nans_m = int(np.isnan(macro).sum())
    print(f'  macro NaN={nans_m}')
    print(f'  macro values:')
    for j, name in enumerate(macro_names):
        v = macro[:, j]
        print(f'    {name:<7}  min={v.min():>10.3f}  max={v.max():>10.3f}  last={v[-1]:>10.3f}')

    # Event section
    if spec.n_event_cols > 0:
        ev = df.iloc[:, 1+spec.ohlcv_block_width+spec.n_macro:].to_numpy(dtype=np.float64)
        nans_e = int(np.isnan(ev).sum())
        print(f'  event cols ({spec.n_event_cols}): NaN={nans_e}')
        for j, en in enumerate(event_names):
            tn = ev[:, 2*j]; sl = ev[:, 2*j+1]
            print(f'    {en:<6}  to_next_h: min={tn.min():.1f} max={tn.max():.1f} mean={tn.mean():.1f}   '
                  f'since_last_h: min={sl.min():.1f} max={sl.max():.1f} mean={sl.mean():.1f}')

    # Span
    print(f'  span: {from_ms(int(ts[0])):%Y-%m-%d %H:%M} → {from_ms(int(ts[-1])):%Y-%m-%d %H:%M}'
          f'  (~{(ts[-1]-ts[0])/(HOUR_MS*24*365):.2f} years)')
    # weekday distribution check (post-weekend filter expectation: ~0%)
    days = (ts // (3600*1000)) // 24
    dow = (days + 3) % 7
    weekday = int(np.sum(dow < 5)); weekend = int(np.sum(dow >= 5))
    print(f'  weekday={weekday:,}  weekend={weekend} ({weekend/len(ts)*100:.2f}%)')

    # dataset build + sample finite
    t0 = time.time()
    ds = build_split_dataset(cfg, split)
    n_anchors = ds.n_anchors
    print(f'  dataset: anchors={n_anchors:,}  total_samples={len(ds):,}  build={time.time()-t0:.2f}s')
    if n_anchors > 0:
        import torch
        s = ds[0]
        ok = bool(torch.isfinite(s['blocks_flat']).all().item() and
                  torch.isfinite(s['target']).all().item())
        print(f'    sample[0]: blocks_flat={tuple(s["blocks_flat"].shape)}  target={tuple(s["target"].shape)}  finite={ok}')

    print()

print(f'TOTAL ANOMALIES: {total_anomalies}')
print('READY' if total_anomalies == 0 else 'INVESTIGATE')
