"""Per-symbol deep analysis on a v3 multi-asset checkpoint.

Usage:
    python qfe_symbol_analysis.py <ckpt_filename> <symbol>

Example:
    python qfe_symbol_analysis.py final_v3_forex_multi_last.safetensors EURGBP
    python qfe_symbol_analysis.py final_v3_forex_multi_last.safetensors EURUSD

Loads the specified checkpoint, runs the test split through it filtered
to the specified symbol, and computes:
  - per-horizon dir.acc, MAE log, MAPE, |pred|/|true|, std(pred)
  - per-horizon dir.acc stratified by predicted magnitude (top quantiles)
  - per-(horizon, threshold) breakeven P&L analysis
  - calibration check (h=4 deciles)
"""
import sys
import numpy as np
import torch
from pathlib import Path
from safetensors.torch import load_file

if len(sys.argv) < 3 or len(sys.argv) > 4:
    print(__doc__); sys.exit(1)
CKPT_NAME = sys.argv[1]
SYMBOL = sys.argv[2]
SPLIT = sys.argv[3] if len(sys.argv) == 4 else 'test'

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.utils import load_config, build_sample_spec
from src.model import QFEModel
from src.dataset import build_split_dataset, collate
from torch.utils.data import DataLoader

cfg = load_config()
symbols = list(cfg.section('data').req('symbols'))
features = list(cfg.section('data').req('csv_columns_per_candle'))
macro_cfg = cfg.section('data').section('macro')
macro_names = ([e['name'] for e in macro_cfg.req('series')]
               if bool(macro_cfg.req('enabled')) else [])
event_names = []
try:
    ec = cfg.section('data').section('event_calendar')
    if bool(ec.req('enabled')):
        event_names = list(ec.req('events'))
except Exception:
    pass
spec = build_sample_spec(cfg.section('model'), symbols, features,
                         macro_names=macro_names, event_names=event_names)
H = spec.horizon_hours
N_EVENT_COLS = 2 * len(event_names)

if SYMBOL not in symbols:
    print(f'ERROR: {SYMBOL} not in {symbols}')
    sys.exit(1)
SYMBOL_IDX = symbols.index(SYMBOL)

# === overrides so we instantiate the model AND get only the chosen symbol ===
# Auto-detect asset_id presence by peeking at the checkpoint keys.
_state_peek = load_file(str(REPO / 'model' / CKPT_NAME), device='cpu')
_has_asset_emb = any('asset_emb' in k for k in _state_peek.keys())
del _state_peek
cfg['model']['asset_id']['enabled'] = _has_asset_emb
cfg['data']['target_only_symbol'] = SYMBOL
print(f'  ckpt has asset_emb: {_has_asset_emb}  → asset_id.enabled set to {_has_asset_emb}')

device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
ckpt_path = REPO / 'model' / CKPT_NAME
print(f'==========  {SYMBOL}  ·  {CKPT_NAME}  ·  device={device}  ==========')

model = QFEModel(cfg, n_symbols=len(symbols), n_macro=len(macro_names),
                 n_event_cols=N_EVENT_COLS)
state = load_file(str(ckpt_path), device='cpu')
missing, unexpected = model.load_state_dict(state, strict=False)
if missing: print(f'! missing keys: {missing[:3]}')
if unexpected: print(f'! unexpected: {unexpected[:3]}')
model.to(device).eval()

ds = build_split_dataset(cfg, SPLIT)
print(f'{SPLIT} samples ({SYMBOL} only): {len(ds):,}')
loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate, num_workers=0)

preds, targets, anchors = [], [], []
with torch.no_grad():
    for batch in loader:
        bf = batch['blocks_flat'].to(device)
        sid = batch['target_symbol_id'].to(device)
        hod = batch['hour_of_day'].to(device)
        dow = batch['day_of_week'].to(device)
        assert (sid == SYMBOL_IDX).all().item()
        out = model(bf, target_symbol_id=sid, hour_of_day=hod, day_of_week=dow)
        preds.append(out.cpu().numpy())
        targets.append(batch['target'].numpy())
        anchors.append(batch['anchor_price'].numpy())

preds = np.concatenate(preds, axis=0)
targets = np.concatenate(targets, axis=0)
anchors = np.concatenate(anchors, axis=0)
N = preds.shape[0]
print(f'\n>>> {SYMBOL} test predictions: {N:,} samples × {H} horizons\n')

# Aggregate test metrics for this symbol
all_dir = float((np.sign(preds) == np.sign(targets)).mean()) * 100
mae_log = float(np.abs(preds - targets).mean())
print(f'AGGREGATE: dir.acc={all_dir:.2f}%   MAE log={mae_log:.5f}')

# === Per-horizon basic metrics ===
print('\n=== Per-horizon metrics ===')
print(f'{"h":>3}  {"dir.acc%":>9}  {"MAE log":>9}  {"MAPE%":>7}  '
      f'{"|pred|µ":>9}  {"|true|µ":>9}  {"|pred|σ":>9}')
for h in range(H):
    pred_h = preds[:, h]; true_h = targets[:, h]
    dir_h = float((np.sign(pred_h) == np.sign(true_h)).mean()) * 100
    mae_lh = float(np.abs(pred_h - true_h).mean())
    pred_price = anchors * np.exp(pred_h); true_price = anchors * np.exp(true_h)
    mape = float((np.abs(pred_price - true_price) / np.maximum(true_price, 1e-12)).mean()) * 100
    print(f'{h+1:>3}  {dir_h:>8.2f}%  {mae_lh:>9.5f}  {mape:>6.3f}%  '
          f'{float(np.abs(pred_h).mean()):>9.5f}  {float(np.abs(true_h).mean()):>9.5f}  '
          f'{float(pred_h.std()):>9.5f}')

# === Stratified by magnitude (top quantiles) ===
print('\n=== Per-horizon dir.acc stratified by |pred| magnitude ===')
print(f'{"h":>3}  {"all":>7}  {"top50%":>7}  {"top30%":>7}  {"top10%":>7}  {"top5%":>7}')
for h in range(H):
    pred_h = preds[:, h]; true_h = targets[:, h]
    sm = (np.sign(pred_h) == np.sign(true_h))
    ap = np.abs(pred_h)
    rows = [float(sm.mean())*100]
    for q in (50, 70, 90, 95):
        thr = np.percentile(ap, q)
        mask = ap >= thr
        rows.append(float(sm[mask].mean()) * 100 if mask.any() else float('nan'))
    print(f'{h+1:>3}  {rows[0]:>6.2f}%  {rows[1]:>6.2f}%  {rows[2]:>6.2f}%  {rows[3]:>6.2f}%  {rows[4]:>6.2f}%')

# === P&L analysis ===
# EURUSD/EURGBP have similar pip economics; assume 1.5 pip cost.
# Cost in log-return space ~ 1.5 * 0.0001 / median_anchor_price
median_anchor = float(np.median(anchors))
COST_LOG = 0.0001 * 1.5 / median_anchor
TEST_HOURS = 4380.0
ANNUAL_HOURS = 365.0 * 24.0
SCALE = ANNUAL_HOURS / TEST_HOURS

print(f'\n=== Breakeven P&L analysis (cost {COST_LOG*100:.4f}%, '
      f'extrapolated to {SCALE:.2f}x test period for annual estimate) ===')
print(f'{"h":>3}  {"thr":>10}  {"n_sel":>7}  {"dir%":>6}  {"E|move|%":>9}  '
      f'{"edge%":>8}  {"trades/yr":>9}  {"P&L%/yr":>9}')

interesting_h = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24]
interesting_q = [0, 50, 70, 90, 95, 98]
best = None
positive_cells = []
for h in interesting_h:
    pred_h = preds[:, h-1]; true_h = targets[:, h-1]
    ap = np.abs(pred_h); sm = (np.sign(pred_h) == np.sign(true_h)); at = np.abs(true_h)
    for q in interesting_q:
        thr = float(np.percentile(ap, q)) if q > 0 else 0.0
        mask = ap >= thr
        n_sel = int(mask.sum())
        if n_sel < 30: continue
        dir_acc = float(sm[mask].mean())
        avg_move = float(at[mask].mean())
        edge = (2*dir_acc - 1) * avg_move - COST_LOG
        trades_yr = n_sel * SCALE
        pnl_yr = edge * trades_yr * 100
        line = (f'{h:>3}  {thr:>10.5f}  {n_sel:>7,d}  {dir_acc*100:>5.2f}%  '
                f'{avg_move*100:>8.4f}%  {edge*100:>+7.4f}%  {trades_yr:>9.0f}  '
                f'{pnl_yr:>+8.2f}%')
        print(line)
        if pnl_yr > 0:
            positive_cells.append((h, q, thr, n_sel, dir_acc, avg_move, edge, pnl_yr))
        if best is None or pnl_yr > best[-1]:
            best = (h, q, thr, n_sel, dir_acc, avg_move, edge, pnl_yr)
    print()

print(f'POSITIVE cells: {len(positive_cells)} / total cells tested')
if best:
    h, q, thr, n_sel, dir_acc, avg_move, edge, pnl_yr = best
    se = np.sqrt(0.5*0.5/n_sel) * 100
    ci_low = max(0, dir_acc*100 - 2*se); ci_high = min(100, dir_acc*100 + 2*se)
    print(f'BEST cell: h={h}  thr={thr:.5f}  (top {100-q}%)  n={n_sel}')
    print(f'  dir.acc={dir_acc*100:.2f}%  (95% CI = [{ci_low:.2f}%, {ci_high:.2f}%])')
    print(f'  est P&L = {pnl_yr:+.2f}%/yr  (5x leverage = {pnl_yr*5:+.2f}%/yr)')

# === Calibration on h=4 ===
print('\n=== Calibration h=4 (decile of |pred| → |true| mean + dir.acc) ===')
h = 4
pred_h = preds[:, h-1]; true_h = targets[:, h-1]
deciles = np.percentile(np.abs(pred_h), np.arange(0, 101, 10))
print(f'{"decile":>7}  {"|pred|µ":>9}  {"|true|µ":>9}  {"dir.acc%":>9}  {"n":>6}')
for i in range(10):
    lo, hi = deciles[i], deciles[i+1]
    mask = (np.abs(pred_h) >= lo) & (np.abs(pred_h) <= hi if i==9 else np.abs(pred_h) < hi)
    n_sel = int(mask.sum())
    if n_sel == 0: continue
    avg_p = float(np.abs(pred_h[mask]).mean())
    avg_t = float(np.abs(true_h[mask]).mean())
    da = float((np.sign(pred_h[mask]) == np.sign(true_h[mask])).mean()) * 100
    print(f'{i+1:>6}  {avg_p:>9.5f}  {avg_t:>9.5f}  {da:>8.2f}%  {n_sel:>6,d}')
