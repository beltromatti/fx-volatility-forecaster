"""Realistic vol-trading simulation for v6_eurusd_vol.

Loads a v6 checkpoint, runs it over the chosen split (test, validation,
or both), and simulates two economically-defensible strategies:

  A) LONG STRADDLE PROXY
     When pred_vol[t,h] >= threshold, "buy vol" at horizon h.
     Per-trade payoff (in log-return units, i.e. fractional move):
         payoff = |realized_log_return[t,h]| - cost_log
     This is the floor model of a long straddle that perfectly captures
     realized vol with zero gamma-scalping slippage. Real-world long
     straddles are MORE expensive (theta decay, variance risk premium
     ~+1-3%/yr in favour of vol sellers), so the numbers below are an
     OPTIMISTIC upper bound for the absolute level. The diff vs baseline
     is the economically-meaningful number.

  B) VOL-DIRECTION BET
     Compare pred_vol[t,h] to the in-split median of pred_vol[*,h].
     If pred >= median, bet "vol up" (long vol).
     If pred <  median, bet "vol down" (short vol).
     Per-trade payoff (log-return units):
         payoff = sign_bet × (|realized_log_return| - median_realized_vol_in_split)
                  - cost_log
     This is symmetric (always trades) and tests whether the model can
     identify vol regime sign relative to its own history.

For each (strategy, horizon, threshold quantile) cell we report:
  - n trades selected
  - mean per-trade payoff %
  - hit rate (% of trades with positive payoff)
  - extrapolated annual P&L % (with horizon-overlap correction)
  - delta vs trade-every-hour baseline (the prediction's ALPHA contribution)

Usage:
    .venv/bin/python scripts/simulate_v6_vol_trading.py [--split test|validation|both]
                                                       [--ckpt final|best]
                                                       [--cost-pip 1.5]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.utils import load_config
from src.model import QFEModel
from src.dataset import build_split_dataset, collate

ANNUAL_HOURS = 365 * 24
HORIZONS = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24]
QUANTILES = [0, 50, 70, 90, 95, 98]   # threshold = pct of pred-vol distribution


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--split', default='test',
                   choices=['test', 'validation', 'both', 'combined'],
                   help="'combined' = train+val+test concat (~10 years; "
                        "the v3-style ultimate cross-check)")
    p.add_argument('--ckpt', default='final',
                   help="'final', 'best', or absolute path to .safetensors")
    p.add_argument('--cost-pip', type=float, default=1.5,
                   help='round-trip cost in pips (default 1.5, per project convention)')
    return p.parse_args()


def resolve_ckpt(arg: str) -> Path:
    if arg == 'final':
        return REPO / 'model/v6_eurusd_vol/final.safetensors'
    if arg == 'best':
        return REPO / 'model/v6_eurusd_vol/checkpoints/step_000003000.safetensors'
    return Path(arg)


def load_model(cfg, ckpt_path: Path, device):
    symbols = list(cfg.section('data').req('symbols'))
    macro = [e['name'] for e in cfg.section('data').section('macro').req('series')]
    events = list(cfg.section('data').section('event_calendar').req('events'))
    model = QFEModel(cfg, n_symbols=len(symbols),
                     n_macro=len(macro), n_event_cols=2 * len(events))
    state = load_file(str(ckpt_path), device='cpu')
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f'! missing keys: {len(missing)}: {missing[:3]}')
    if unexpected:
        print(f'! unexpected keys: {len(unexpected)}: {unexpected[:3]}')
    model.to(device).eval()
    return model


@torch.no_grad()
def predict_split(cfg, model, device, split: str):
    """Returns (preds_log_vol, targets_log_vol, anchor_prices, hours_in_split)."""
    ds = build_split_dataset(cfg, split)
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate)
    preds_l, targets_l, anchors_l = [], [], []
    for b in loader:
        out = model(b['blocks_flat'].to(device),
                    target_symbol_id=b['target_symbol_id'].to(device),
                    hour_of_day=b['hour_of_day'].to(device),
                    day_of_week=b['day_of_week'].to(device))
        preds_l.append(out.cpu().numpy())
        targets_l.append(b['target'].numpy())
        anchors_l.append(b['anchor_price'].numpy())
    preds = np.concatenate(preds_l, axis=0)
    targets = np.concatenate(targets_l, axis=0)
    anchors = np.concatenate(anchors_l, axis=0)
    ts = ds._table.timestamps_ms
    hours = float((ts[-1] - ts[0]) / (3600 * 1000)) if ts.size > 1 else 0.0
    return preds, targets, anchors, hours


def cost_log_for(anchor: np.ndarray, cost_pip: float) -> float:
    median_anchor = float(np.median(anchor)) if anchor.size else 1.0
    return (cost_pip * 1e-4) / max(median_anchor, 1e-12)


def realized_abs_return_from_log_vol_target(target_log_vol: np.ndarray,
                                            eps: float = 1e-9) -> np.ndarray:
    """Recover |signed log-return| from the dataset's log_abs_return target.
    Inverse of: target = log(|r| + eps) -> |r| = exp(target) - eps."""
    return np.maximum(np.exp(target_log_vol) - eps, 0.0)


def strategy_long_straddle(preds, targets, anchors, hours, cost_pip):
    """A) Long-straddle proxy: payoff = |r| - cost when pred >= threshold."""
    cost = cost_log_for(anchors, cost_pip)
    realized = realized_abs_return_from_log_vol_target(targets)
    rows = []
    annual_scale = ANNUAL_HOURS / max(1.0, hours)
    # Population baseline: trade every hour at horizon h
    for h in HORIZONS:
        rh = realized[:, h - 1]
        pop_payoff = float(rh.mean() - cost)
        for q in QUANTILES:
            ph = preds[:, h - 1]
            thr = float(np.percentile(ph, q)) if q > 0 else float('-inf')
            mask = ph >= thr
            n_sel = int(mask.sum())
            if n_sel < 30:
                continue
            payoff_sel = rh[mask] - cost
            mean_payoff = float(payoff_sel.mean())
            hit_rate = float((payoff_sel > 0).mean())
            n_trades_yr = (n_sel * annual_scale) / h        # overlap correction
            pnl_yr_pct = mean_payoff * n_trades_yr * 100.0
            # Alpha = how much MORE we make per trade vs trading-every-hour
            alpha_per_trade = mean_payoff - pop_payoff
            alpha_yr_pct = alpha_per_trade * n_trades_yr * 100.0
            rows.append((h, q, n_sel, mean_payoff, hit_rate,
                         n_trades_yr, pnl_yr_pct, alpha_yr_pct))
    return rows, cost


def strategy_vol_direction(preds, targets, anchors, hours, cost_pip):
    """B) Symmetric vol-direction bet vs in-split median of pred & realized."""
    cost = cost_log_for(anchors, cost_pip)
    realized = realized_abs_return_from_log_vol_target(targets)
    annual_scale = ANNUAL_HOURS / max(1.0, hours)
    rows = []
    for h in HORIZONS:
        ph = preds[:, h - 1]
        rh = realized[:, h - 1]
        pred_med = float(np.median(ph))
        real_med = float(np.median(rh))
        bet = np.sign(ph - pred_med).astype(np.float64)   # +1 for high-vol bet, -1 for low
        bet[bet == 0] = 1.0  # tie-break
        payoff = bet * (rh - real_med) - cost
        n = int(payoff.size)
        mean_p = float(payoff.mean())
        hit_rate = float((payoff > 0).mean())
        n_trades_yr = (n * annual_scale) / h
        pnl_yr_pct = mean_p * n_trades_yr * 100.0
        rows.append((h, n, mean_p, hit_rate, n_trades_yr, pnl_yr_pct))
    return rows, cost


def print_long_straddle(name: str, rows, cost):
    print(f'\n[{name}]  STRATEGY A — Long straddle proxy   (cost = {cost*100:.4f}% per trade)')
    print(f'{"h":>3}  {"qtile":>5}  {"n":>5}  {"avg payoff%":>11}  {"hit%":>5}  '
          f'{"trades/yr":>9}  {"P&L%/yr":>9}  {"alpha%/yr":>10}')
    rows_sorted = sorted(rows, key=lambda r: r[7], reverse=True)
    for (h, q, n, mp, hit, ty, pnl, alpha) in rows_sorted[:20]:
        print(f'{h:>3}  {q:>5}  {n:>5}  {mp*100:>+10.5f}%  {hit*100:>4.1f}%  '
              f'{ty:>9.0f}  {pnl:>+8.2f}%  {alpha:>+9.2f}%')


def print_vol_direction(name: str, rows, cost):
    print(f'\n[{name}]  STRATEGY B — Vol-direction bet (vs in-split median)   (cost = {cost*100:.4f}% per trade)')
    print(f'{"h":>3}  {"n":>5}  {"avg payoff%":>11}  {"hit%":>5}  '
          f'{"trades/yr":>9}  {"P&L%/yr":>9}')
    for (h, n, mp, hit, ty, pnl) in rows:
        print(f'{h:>3}  {n:>5}  {mp*100:>+10.5f}%  {hit*100:>4.1f}%  '
              f'{ty:>9.0f}  {pnl:>+8.2f}%')


def per_split(cfg, model, device, split: str, cost_pip: float):
    print(f'\n========== {split.upper()} SPLIT ==========')
    preds, targets, anchors, hours = predict_split(cfg, model, device, split)
    print(f'N samples: {preds.shape[0]:,}   horizons: {preds.shape[1]}   '
          f'span: {hours:.0f} h ({hours/24/30:.1f} months)')
    rows_a, cost = strategy_long_straddle(preds, targets, anchors, hours, cost_pip)
    print_long_straddle(split, rows_a, cost)
    rows_b, _ = strategy_vol_direction(preds, targets, anchors, hours, cost_pip)
    print_vol_direction(split, rows_b, cost)
    return preds, targets


def per_split_combined(cfg, model, device, cost_pip: float):
    """Concatenate train + val + test predictions/targets/anchors and
    run the strategies on the unified ~10-year array. NOTE: train was
    used to fit the model, so combined IC is biased upward vs OOS-only;
    interpret combined results as 'what would the strategy have made
    over the full historical window if we had had this exact model
    trained on this exact data the whole time' — useful for stability
    sanity-check, NOT as a clean OOS claim."""
    print('\n========== COMBINED  (train + val + test, ~10 years) ==========')
    splits_data = []
    total_hours = 0.0
    for split in ['train', 'validation', 'test']:
        preds, targets, anchors, hours = predict_split(cfg, model, device, split)
        splits_data.append((preds, targets, anchors, hours, split))
        total_hours += hours
        print(f'  {split:12s}: N={preds.shape[0]:>6,}   '
              f'span={hours:>6.0f}h ({hours/24/30:>5.2f} months)')
    preds = np.concatenate([s[0] for s in splits_data], axis=0)
    targets = np.concatenate([s[1] for s in splits_data], axis=0)
    anchors = np.concatenate([s[2] for s in splits_data], axis=0)
    print(f'  COMBINED    : N={preds.shape[0]:>6,}   '
          f'total_span={total_hours:>6.0f}h ({total_hours/24/365:>5.2f} years)')
    rows_a, cost = strategy_long_straddle(preds, targets, anchors, total_hours, cost_pip)
    print_long_straddle('combined', rows_a, cost)
    rows_b, _ = strategy_vol_direction(preds, targets, anchors, total_hours, cost_pip)
    print_vol_direction('combined', rows_b, cost)
    return preds, targets


def main():
    args = parse_args()
    cfg = load_config()
    device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
    ckpt = resolve_ckpt(args.ckpt)
    print(f'ckpt   : {ckpt}')
    print(f'split  : {args.split}')
    print(f'device : {device}')
    print(f'cost   : {args.cost_pip} pip round-trip')
    if not ckpt.exists():
        print(f'! ckpt not found: {ckpt}')
        sys.exit(1)
    model = load_model(cfg, ckpt, device)
    if args.split == 'both':
        per_split(cfg, model, device, 'test', args.cost_pip)
        per_split(cfg, model, device, 'validation', args.cost_pip)
    elif args.split == 'combined':
        per_split_combined(cfg, model, device, args.cost_pip)
    else:
        per_split(cfg, model, device, args.split, args.cost_pip)
    print('\nReminders:')
    print('  - Strategy A is OPTIMISTIC: real-world long-straddle bleeds extra')
    print('    via theta decay + variance risk premium (~+1-3%/yr to vol sellers).')
    print('    The honest read is the alpha%/yr column (top-quantile vs blind).')
    print('  - The horizon-overlap correction divides trades/yr by horizon h')
    print('    (positions held for h hours overlap; non-overlapping equivalent).')


if __name__ == '__main__':
    main()
