"""EURGBP-only analysis on the v3 multi-asset model's test predictions.

Loads the BEST checkpoint (val-loss winner) and runs the full test split
through it, BUT only consumes the EURGBP target samples. Then computes:
  - per-horizon dir.acc, MAE log, MAPE, avg move
  - per-horizon directional accuracy STRATIFIED by predicted magnitude
    (= what the user proposed: "trade only when prediction is substantial")
  - per-(horizon, threshold) breakeven P&L analysis under realistic costs
"""
import sys, math
import numpy as np
import torch
from pathlib import Path
from safetensors.torch import load_file

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.utils import load_config, build_sample_spec
from src.model import QFEModel
from src.dataset import build_split_dataset, collate
from torch.utils.data import DataLoader

cfg = load_config()
symbols = list(cfg.section('data').req('symbols'))
features = list(cfg.section('data').req('csv_columns_per_candle'))
macro_names = [e['name'] for e in cfg.section('data').section('macro').req('series')]
spec = build_sample_spec(cfg.section('model'), symbols, features, macro_names=macro_names)
H = spec.horizon_hours
EURGBP_IDX = symbols.index('EURGBP')

# === Override config temporarily so we instantiate the v3 model with asset_id ===
cfg.section('model').section('asset_id')['enabled'] = True

device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
print(f'device: {device}')

model = QFEModel(cfg, n_symbols=len(symbols), n_macro=len(macro_names))
ckpt_path = REPO / 'model/v3_multi/checkpoints/best.safetensors'
print(f'loading {ckpt_path.name}')
state = load_file(str(ckpt_path), device='cpu')
missing, unexpected = model.load_state_dict(state, strict=False)
if missing: print(f'  ! missing keys: {missing[:3]}')
if unexpected: print(f'  ! unexpected: {unexpected[:3]}')
model.to(device).eval()
print(f'  model loaded: {sum(p.numel() for p in model.parameters()):,} params')

# === Build test dataset; current config has target_only_symbol=EURGBP, so this gives ONLY EURGBP samples ===
ds = build_split_dataset(cfg, 'test')
print(f'test samples (EURGBP only): {len(ds):,}')
loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate, num_workers=0)

# === Run predictions ===
preds = []
targets = []
anchors = []
with torch.no_grad():
    for batch in loader:
        bf = batch['blocks_flat'].to(device)
        sid = batch['target_symbol_id'].to(device)
        hod = batch['hour_of_day'].to(device)
        dow = batch['day_of_week'].to(device)
        # sanity: all sid should be EURGBP_IDX
        assert (sid == EURGBP_IDX).all().item()
        out = model(bf, target_symbol_id=sid, hour_of_day=hod, day_of_week=dow)
        preds.append(out.cpu().numpy())
        targets.append(batch['target'].numpy())
        anchors.append(batch['anchor_price'].numpy())

preds = np.concatenate(preds, axis=0)        # (N, 24)  predicted log-returns
targets = np.concatenate(targets, axis=0)    # (N, 24)  true log-returns
anchors = np.concatenate(anchors, axis=0)    # (N,)     anchor prices

N = preds.shape[0]
print(f'\n========  EURGBP test predictions: {N:,} samples × {H} horizons  ========\n')

# === Per-horizon basic metrics ===
print('=== Per-horizon EURGBP-only metrics ===')
print(f'{"h":>3}  {"dir.acc%":>9}  {"MAE log":>9}  {"MAPE%":>7}  '
      f'{"|pred|µ":>9}  {"|true|µ":>9}  {"|pred|σ":>9}')
per_h = []
for h in range(H):
    pred_h = preds[:, h]
    true_h = targets[:, h]
    dir_h = float((np.sign(pred_h) == np.sign(true_h)).mean()) * 100
    mae_log = float(np.abs(pred_h - true_h).mean())
    # MAPE in price space
    pred_price = anchors * np.exp(pred_h)
    true_price = anchors * np.exp(true_h)
    mape = float((np.abs(pred_price - true_price) / np.maximum(true_price, 1e-12)).mean()) * 100
    avg_pred_mag = float(np.abs(pred_h).mean())
    avg_true_mag = float(np.abs(true_h).mean())
    std_pred = float(pred_h.std())
    print(f'{h+1:>3}  {dir_h:>8.2f}%  {mae_log:>9.5f}  {mape:>6.3f}%  '
          f'{avg_pred_mag:>9.5f}  {avg_true_mag:>9.5f}  {std_pred:>9.5f}')
    per_h.append((h+1, dir_h, mae_log, mape, avg_pred_mag, avg_true_mag, std_pred))

# === Stratified by predicted magnitude (per horizon) ===
# For each horizon, bucket predictions by |pred| percentile, see if dir.acc
# improves on the "high-magnitude" bucket (= the "trade only when confident" case).
print('\n=== Per-horizon dir.acc stratified by |pred| magnitude (top quantiles) ===')
print(f'{"h":>3}  {"all":>7}  {"top50%":>7}  {"top30%":>7}  {"top10%":>7}  {"top5%":>7}')
strat_per_h = []
for h in range(H):
    pred_h = preds[:, h]
    true_h = targets[:, h]
    sign_match = (np.sign(pred_h) == np.sign(true_h))
    abs_pred = np.abs(pred_h)
    rows = [float(sign_match.mean())*100]
    for q in (50, 70, 90, 95):
        thr = np.percentile(abs_pred, q)
        mask = abs_pred >= thr
        n_sel = int(mask.sum())
        if n_sel > 0:
            rows.append(float(sign_match[mask].mean()) * 100)
        else:
            rows.append(float('nan'))
    print(f'{h+1:>3}  {rows[0]:>6.2f}%  {rows[1]:>6.2f}%  {rows[2]:>6.2f}%  {rows[3]:>6.2f}%  {rows[4]:>6.2f}%')
    strat_per_h.append((h+1, rows))

# === Breakeven analysis: profitability per (horizon, threshold) ===
# Cost assumption: 1.5 pip per round-trip on EURGBP. EURGBP ~0.85, 1 pip = 0.0001
# → cost in log-return space ≈ 0.0001 * 1.5 / 0.85 ≈ 0.000176 (~0.018%)
COST_LOG = 0.0001 * 1.5 / 0.85   # round-trip cost as fraction of price
print(f'\n=== Breakeven analysis (round-trip cost = 1.5 pip ≈ {COST_LOG*100:.3f}%) ===')
print(f'For each (horizon, |pred| threshold) cell:')
print(f'  edge_per_trade = (2*dir_acc - 1) * E[|move| on selected] - cost')
print(f'  trades_per_year ≈ N_selected * (252*24/N_test_samples)  -- assuming 24h availability')
print(f'  P&L_year = edge * trades_per_year * 100   (in % of notional, no leverage)\n')

print(f'{"h":>3}  {"thr":>10}  {"n_sel":>7}  {"dir%":>6}  {"E|move|%":>9}  {"edge%":>8}  {"trades/yr":>9}  {"P&L%/yr":>8}')

# trade frequency assumption: if model fires N_sel signals on N test samples,
# and test covers ~6 months ≈ 4380 hours, and we trade once per anchor:
TEST_HOURS_COVERED = 4380.0
ANNUAL_HOURS = 365.0 * 24.0
SCALE_PER_YEAR = ANNUAL_HOURS / TEST_HOURS_COVERED

# Pick interesting horizons + thresholds
interesting_horizons = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24]
interesting_quantiles = [0, 50, 70, 90, 95, 98]

best_cell = None
for h in interesting_horizons:
    pred_h = preds[:, h-1]
    true_h = targets[:, h-1]
    abs_pred = np.abs(pred_h)
    sign_match = (np.sign(pred_h) == np.sign(true_h))
    abs_true = np.abs(true_h)

    for q in interesting_quantiles:
        thr = float(np.percentile(abs_pred, q)) if q > 0 else 0.0
        mask = abs_pred >= thr
        n_sel = int(mask.sum())
        if n_sel < 30: continue
        dir_acc = float(sign_match[mask].mean())
        avg_move = float(abs_true[mask].mean())
        edge = (2*dir_acc - 1) * avg_move - COST_LOG
        trades_per_year = n_sel * SCALE_PER_YEAR
        pnl_year = edge * trades_per_year * 100  # in %
        print(f'{h:>3}  {thr:>10.5f}  {n_sel:>7,d}  {dir_acc*100:>5.2f}%  '
              f'{avg_move*100:>8.4f}%  {edge*100:>+7.4f}%  {trades_per_year:>9.0f}  '
              f'{pnl_year:>+7.2f}%')
        if best_cell is None or pnl_year > best_cell['pnl_year']:
            best_cell = dict(h=h, q=q, thr=thr, n_sel=n_sel, dir_acc=dir_acc,
                              avg_move=avg_move, edge=edge, trades_per_year=trades_per_year,
                              pnl_year=pnl_year)
    print()

print('=== Best (horizon, threshold) cell by annual P&L ===')
if best_cell:
    print(f'  h={best_cell["h"]}  pred|>{best_cell["thr"]:.5f}  '
          f'(top {100 - (best_cell["q"] if best_cell["q"] else 0)}% of predictions)')
    print(f'  n_signals = {best_cell["n_sel"]:,}  on test set (= {best_cell["trades_per_year"]:.0f} signals/year)')
    print(f'  directional accuracy: {best_cell["dir_acc"]*100:.2f}%')
    print(f'  avg true move on signals: {best_cell["avg_move"]*100:.4f}%')
    print(f'  edge per trade (after cost): {best_cell["edge"]*100:+.4f}%')
    print(f'  est. annual P&L (no leverage, no compounding): {best_cell["pnl_year"]:+.2f}%')
    print(f'  with 5x forex leverage: {best_cell["pnl_year"]*5:+.2f}%/yr')

# === Calibration: is |pred| actually correlated with |true|? ===
print('\n=== Calibration check: |pred| vs |true| (h=4 only as representative) ===')
h = 4
pred_h = preds[:, h-1]
true_h = targets[:, h-1]
# bucket by predicted magnitude decile
deciles = np.percentile(np.abs(pred_h), np.arange(0, 101, 10))
print(f'{"decile":>7}  {"|pred|":>9}  {"|true|":>9}  {"dir.acc%":>9}')
for i in range(10):
    lo, hi = deciles[i], deciles[i+1]
    mask = (np.abs(pred_h) >= lo) & (np.abs(pred_h) < (hi if i<9 else hi+1e-9))
    if mask.sum() == 0: continue
    avg_pred = float(np.abs(pred_h[mask]).mean())
    avg_true = float(np.abs(true_h[mask]).mean())
    dir_a = float((np.sign(pred_h[mask]) == np.sign(true_h[mask])).mean())
    print(f'{i+1:>6}  {avg_pred:>9.5f}  {avg_true:>9.5f}  {dir_a*100:>8.2f}%')
