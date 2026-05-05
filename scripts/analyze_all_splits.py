"""Run the same per-symbol analysis on train + val + test for one symbol,
showing per-split AND combined results so we can see if the test-set
edge persists out-of-sample over 10 years.

Usage:  python qfe_all_splits.py <ckpt_filename> <symbol>
"""
import sys, time
import numpy as np
import torch
from pathlib import Path
from safetensors.torch import load_file

if len(sys.argv) != 3:
    print(__doc__); sys.exit(1)
CKPT = sys.argv[1]
SYM = sys.argv[2]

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

if SYM not in symbols:
    print(f'ERROR: {SYM} not in {symbols}'); sys.exit(1)
S_IDX = symbols.index(SYM)

cfg['model']['asset_id']['enabled'] = True
cfg['data']['target_only_symbol'] = SYM

device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
ckpt_path = REPO / 'model' / CKPT
print(f'==========  {SYM}  ·  {CKPT}  ·  device={device}  ==========')

model = QFEModel(cfg, n_symbols=len(symbols), n_macro=len(macro_names))
state = load_file(str(ckpt_path), device='cpu')
model.load_state_dict(state, strict=False)
model.to(device).eval()

# === Run inference on all 3 splits ===
all_preds = {}
all_targets = {}
all_anchors = {}
for split in ('train', 'validation', 'test'):
    t0 = time.time()
    ds = build_split_dataset(cfg, split)
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate, num_workers=0)
    preds_l, targets_l, anchors_l = [], [], []
    with torch.no_grad():
        for batch in loader:
            bf = batch['blocks_flat'].to(device)
            sid = batch['target_symbol_id'].to(device)
            hod = batch['hour_of_day'].to(device)
            dow = batch['day_of_week'].to(device)
            assert (sid == S_IDX).all().item()
            out = model(bf, target_symbol_id=sid, hour_of_day=hod, day_of_week=dow)
            preds_l.append(out.cpu().numpy())
            targets_l.append(batch['target'].numpy())
            anchors_l.append(batch['anchor_price'].numpy())
    all_preds[split] = np.concatenate(preds_l, axis=0)
    all_targets[split] = np.concatenate(targets_l, axis=0)
    all_anchors[split] = np.concatenate(anchors_l, axis=0)
    print(f'  {split:<10}  n={all_preds[split].shape[0]:>6,d}  inference={time.time()-t0:.1f}s')

# === Per-split aggregate dir.acc + MSE ===
print(f'\n==========  PER-SPLIT SUMMARY ({SYM})  ==========')
print(f'{"split":<10}  {"n":>7}  {"dir.acc%":>9}  {"MAE log":>9}  {"weighted MSE":>14}')
h_w_np = np.linspace(1.0, 0.2, H)
for split in ('train', 'validation', 'test'):
    p = all_preds[split]; t = all_targets[split]
    dir_a = float((np.sign(p) == np.sign(t)).mean()) * 100
    mae = float(np.abs(p - t).mean())
    wmse = float((((p - t) ** 2) * h_w_np[None, :]).sum(axis=-1).mean())
    print(f'{split:<10}  {p.shape[0]:>7,d}  {dir_a:>8.2f}%  {mae:>9.5f}  {wmse:>14.6f}')

# === Per-horizon dir.acc, per-split ===
print(f'\n==========  PER-HORIZON DIR.ACC% ({SYM}) ==========')
print(f'{"h":>3}  {"train":>7}  {"val":>7}  {"test":>7}  {"COMBINED":>9}  {"std(dir%)":>10}')
combined_p = np.concatenate([all_preds['train'], all_preds['validation'], all_preds['test']], axis=0)
combined_t = np.concatenate([all_targets['train'], all_targets['validation'], all_targets['test']], axis=0)
combined_a = np.concatenate([all_anchors['train'], all_anchors['validation'], all_anchors['test']], axis=0)

per_h_split = {}
for h in range(H):
    row = {}
    for split in ('train','validation','test'):
        p = all_preds[split][:, h]; t = all_targets[split][:, h]
        row[split] = float((np.sign(p) == np.sign(t)).mean()) * 100
    p_c = combined_p[:, h]; t_c = combined_t[:, h]
    row['combined'] = float((np.sign(p_c) == np.sign(t_c)).mean()) * 100
    per_h_split[h] = row
    vals = [row['train'], row['validation'], row['test']]
    std_split = float(np.std(vals))
    print(f'{h+1:>3}  {row["train"]:>6.2f}%  {row["validation"]:>6.2f}%  {row["test"]:>6.2f}%  '
          f'{row["combined"]:>8.2f}%  {std_split:>9.2f}%')

# === Combined per-horizon stratified ===
print(f'\n==========  COMBINED (10y) per-horizon dir.acc stratified by |pred|  ==========')
print(f'{"h":>3}  {"all":>7}  {"top50%":>7}  {"top30%":>7}  {"top10%":>7}  {"top5%":>7}  {"n_top10%":>9}')
for h in range(H):
    p_h = combined_p[:, h]; t_h = combined_t[:, h]
    sm = (np.sign(p_h) == np.sign(t_h))
    ap = np.abs(p_h)
    rows = [float(sm.mean())*100]
    n_top10 = 0
    for q in (50, 70, 90, 95):
        thr = np.percentile(ap, q)
        mask = ap >= thr
        rows.append(float(sm[mask].mean()) * 100 if mask.any() else float('nan'))
        if q == 90: n_top10 = int(mask.sum())
    print(f'{h+1:>3}  {rows[0]:>6.2f}%  {rows[1]:>6.2f}%  {rows[2]:>6.2f}%  '
          f'{rows[3]:>6.2f}%  {rows[4]:>6.2f}%  {n_top10:>9,d}')

# === Combined breakeven ===
median_anchor = float(np.median(combined_a))
COST_LOG = 0.0001 * 1.5 / median_anchor
TEN_YEAR_HOURS = 87648.0  # approx 10y
SCALE = 365.0 * 24.0 / TEN_YEAR_HOURS  # per year
print(f'\n==========  COMBINED 10y breakeven (cost {COST_LOG*100:.4f}%, scale to annual)  ==========')
print(f'{"h":>3}  {"thr":>10}  {"n_sel":>7}  {"dir%":>6}  {"E|move|%":>9}  '
      f'{"edge%":>8}  {"trades/yr":>9}  {"P&L%/yr":>9}  {"95%CI dir":>14}')
positive = 0
best = None
for h in [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24]:
    p_h = combined_p[:, h-1]; t_h = combined_t[:, h-1]
    ap = np.abs(p_h); sm = (np.sign(p_h) == np.sign(t_h)); at = np.abs(t_h)
    for q in [0, 50, 70, 90, 95, 98]:
        thr = float(np.percentile(ap, q)) if q > 0 else 0.0
        mask = ap >= thr
        n_sel = int(mask.sum())
        if n_sel < 30: continue
        dir_a = float(sm[mask].mean())
        avg_m = float(at[mask].mean())
        edge = (2*dir_a - 1) * avg_m - COST_LOG
        tr_yr = n_sel * SCALE
        pnl = edge * tr_yr * 100
        se = np.sqrt(0.5*0.5/n_sel) * 100
        ci_lo = max(0, dir_a*100 - 2*se); ci_hi = min(100, dir_a*100 + 2*se)
        ci_str = f'[{ci_lo:.2f},{ci_hi:.2f}]'
        print(f'{h:>3}  {thr:>10.5f}  {n_sel:>7,d}  {dir_a*100:>5.2f}%  '
              f'{avg_m*100:>8.4f}%  {edge*100:>+7.4f}%  {tr_yr:>9.0f}  '
              f'{pnl:>+8.2f}%  {ci_str:>14}')
        if pnl > 0: positive += 1
        if best is None or pnl > best[-1]:
            best = (h, thr, n_sel, dir_a, avg_m, edge, pnl)
    print()

print(f'COMBINED: {positive} positive cells')
if best:
    h, thr, n, da, am, ed, pl = best
    se = np.sqrt(0.5*0.5/n) * 100
    print(f'BEST cell: h={h} thr={thr:.5f} n={n}  dir={da*100:.2f}% (CI ±{2*se:.2f}%)  P&L={pl:+.2f}%/yr')
