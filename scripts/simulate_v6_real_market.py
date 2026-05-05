"""Realistic vol-trading simulation for v6 with real-market economics.

The "naive" simulator (scripts/simulate_v6_vol_trading.py) treats long-vol
P&L as |realized_return| - flat_cost. That ignores the THREE largest
real-world cost components:

  1. IMPLIED VOL PREMIUM
     Long straddles pay |realized| - implied_vol_premium, not
     |realized| - 0. The implied vol premium IV_h ≈ E[|return| at h]
     under risk-neutral measure, which equals real-world expectation
     plus a VARIANCE RISK PREMIUM (vol sellers earn ~5-10% over the
     real expected vol, in expectation, on major FX pairs).
  2. OPTION BID-ASK
     OTC FX option bid-ask (roundtrip) is roughly 5-10% of premium
     for 1d ATM EURUSD options. At 1d EURUSD IV ~8%, premium ~0.4%
     of notional, spread ~0.04% of notional roundtrip.
  3. SLIPPAGE / GAMMA-HEDGING / FUNDING
     For sub-day horizons (h<24) there's no native option product;
     synthesizing via spot+option costs more. We add 0.02% notional
     for any horizon.

This script:
  A) Loads v6 final on the test split.
  B) Builds an IV-proxy time series from EURUSD's own rolling 30d
     realized volatility (a causal lookback, no leakage), scaled by
     the FX variance risk premium factor of 1.10. EVZ (CBOE EuroVol
     Index) is the published proxy for this — but it stopped publishing
     in March 2025, so we synthesize it.
  C) Simulates both strategies with REAL costs:
       cost_per_trade = bid_ask_pct_of_premium * IV_premium + flat_slippage
     Strategy A_real:  Long straddle when pred is in top-q-percentile.
                       payoff = |realized| - IV_h - cost
     Strategy B_real:  Symmetric. bet = sign(exp(pred) - IV_h_premium).
                       payoff = bet * (|realized| - IV_h_premium) - cost
       (B_real is the cleaner economic test: NO arbitrary in-split
        median; the model competes against the market's IV pricing.)
  D) Sensitivity table over three cost regimes (optimistic / realistic
     / conservative) so you can see how brittle the alpha is.

Run:
    .venv/bin/python scripts/simulate_v6_real_market.py [--ckpt final|best]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.utils import load_config
from src.model import QFEModel
from src.dataset import build_split_dataset, collate

ANNUAL_HOURS = 365.0 * 24.0
ROLL_WINDOW_HOURS = 720          # 30 days for IV proxy
VRP_FACTOR = 1.10                # ~10% variance risk premium for FX majors (Bollerslev 2009 et seq)
HORIZONS = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24]
QUANTILES = [50, 70, 90, 95]

# Cost regimes: (label, bid_ask_pct_of_premium, flat_slippage_pct_of_notional)
# Roundtrip costs.
COST_REGIMES = [
    ("optimistic ", 0.05, 0.0001),   # 5% spread of premium  + 1pip slippage
    ("realistic  ", 0.10, 0.0002),   # 10% spread of premium + 2pip slippage
    ("conservative", 0.15, 0.0003),  # 15% spread of premium + 3pip slippage
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default='final',
                   choices=['final', 'best'])
    return p.parse_args()


def resolve_ckpt(arg: str) -> Path:
    if arg == 'final':
        return REPO / 'model/v6_eurusd_vol/final.safetensors'
    return REPO / 'model/v6_eurusd_vol/checkpoints/step_000003000.safetensors'


def load_model(cfg, ckpt_path: Path, device):
    symbols = list(cfg.section('data').req('symbols'))
    macro = [e['name'] for e in cfg.section('data').section('macro').req('series')]
    events = list(cfg.section('data').section('event_calendar').req('events'))
    model = QFEModel(cfg, n_symbols=len(symbols),
                     n_macro=len(macro), n_event_cols=2 * len(events))
    state = load_file(str(ckpt_path), device='cpu')
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    return model


@torch.no_grad()
def predict_split(cfg, model, device, split: str):
    ds = build_split_dataset(cfg, split)
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate)
    preds_l, targets_l, anchors_l, ts_l = [], [], [], []
    for b in loader:
        out = model(b['blocks_flat'].to(device),
                    target_symbol_id=b['target_symbol_id'].to(device),
                    hour_of_day=b['hour_of_day'].to(device),
                    day_of_week=b['day_of_week'].to(device))
        preds_l.append(out.cpu().numpy())
        targets_l.append(b['target'].numpy())
        anchors_l.append(b['anchor_price'].numpy())
        ts_l.extend(b['anchor_ts_ms'])
    preds = np.concatenate(preds_l, axis=0)
    targets = np.concatenate(targets_l, axis=0)
    anchors = np.concatenate(anchors_l, axis=0)
    ts = np.array(ts_l, dtype=np.int64)
    hours = float((ts[-1] - ts[0]) / (3600 * 1000)) if ts.size > 1 else 0.0
    return preds, targets, anchors, ts, hours, ds


def build_iv_proxy_series(ds, eurusd_idx: int) -> pd.Series:
    """Build a hourly time-series of 30d-rolling IV proxy in ANNUALIZED
    log-return units, indexed by the wide CSV's full timestamp axis.
    Causal: at each hour H, only uses returns up to H-1."""
    spec = ds.spec
    cph = spec.candles_per_hour
    feats = spec.features_per_candle
    per_sym = spec.per_symbol_block_width
    idx_1h_close_inblock = (cph["5m"] + cph["15m"] + cph["30m"]) * feats \
        + list(spec.feature_names).index("c")
    close_col = eurusd_idx * per_sym + idx_1h_close_inblock
    closes = ds._table.values[:, close_col].astype(np.float64)
    ts = ds._table.timestamps_ms
    # Hourly log returns
    log_ret = np.diff(np.log(np.maximum(closes, 1e-12)))
    log_ret = np.concatenate([[0.0], log_ret])
    s = pd.Series(log_ret, index=pd.to_datetime(ts, unit='ms', utc=True))
    # Rolling 30d std × sqrt(annual/window) → annualized vol
    rv30 = s.rolling(ROLL_WINDOW_HOURS, min_periods=ROLL_WINDOW_HOURS // 2).std()
    rv30_annualized = rv30 * np.sqrt(ANNUAL_HOURS)
    # Apply variance risk premium multiplier to convert RV → IV
    iv_proxy = rv30_annualized * VRP_FACTOR
    iv_proxy = iv_proxy.bfill().ffill()
    return iv_proxy


def lookup_iv_for_anchors(iv_series: pd.Series, anchor_ts_ms: np.ndarray) -> np.ndarray:
    """For each anchor timestamp, return the IV-proxy value AT that
    timestamp (using the rolling vol computed from data UP TO H, which
    is causal because rolling.std at index H uses indices [H-W+1..H],
    all of which are pre-anchor returns)."""
    anchor_dt = pd.to_datetime(anchor_ts_ms, unit='ms', utc=True)
    return iv_series.reindex(anchor_dt, method='ffill').values


def horizon_premium_log_units(iv_annualized: np.ndarray, h: int) -> np.ndarray:
    """Convert annualized IV to expected absolute move at horizon h hours.
    Black-Scholes: σ_h = σ_annual * sqrt(h/8760).
    For ATM straddle, E[|move|] = σ × sqrt(2/π) ≈ 0.7979 × σ."""
    sigma_h = iv_annualized * np.sqrt(h / ANNUAL_HOURS)
    return sigma_h * np.sqrt(2.0 / np.pi)


def realized_abs_return(target_log_vol: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    return np.maximum(np.exp(target_log_vol) - eps, 0.0)


def strategy_A_real(preds, realized_abs, iv_annual, hours_in_split,
                     bid_ask_frac, flat_slip):
    """Long straddle when pred is in top q-percentile.
       payoff = |r| - premium - cost
       cost   = bid_ask_frac * premium + flat_slip
    Returns rows: (h, q, n_sel, mean_payoff_pct, hit%, trades_yr,
                   pnl_yr_pct, alpha_yr_pct)."""
    out = []
    annual_scale = ANNUAL_HOURS / max(1.0, hours_in_split)
    for h in HORIZONS:
        rh = realized_abs[:, h - 1]
        prem = horizon_premium_log_units(iv_annual, h)
        cost = bid_ask_frac * prem + flat_slip
        # Population baseline = take EVERY hour
        pop_payoff_per_trade = float((rh - prem - cost).mean())
        for q in QUANTILES:
            ph = preds[:, h - 1]
            thr = float(np.percentile(ph, q))
            mask = ph >= thr
            n_sel = int(mask.sum())
            if n_sel < 30:
                continue
            payoff = rh[mask] - prem[mask] - cost[mask]
            mean_payoff = float(payoff.mean())
            hit = float((payoff > 0).mean())
            n_trades_yr = (n_sel * annual_scale) / h
            pnl_yr = mean_payoff * n_trades_yr * 100.0
            alpha_per_trade = mean_payoff - pop_payoff_per_trade
            alpha_yr = alpha_per_trade * n_trades_yr * 100.0
            out.append((h, q, n_sel, mean_payoff, hit,
                        n_trades_yr, pnl_yr, alpha_yr))
    return out


def strategy_B_real(preds, realized_abs, iv_annual, hours_in_split,
                     bid_ask_frac, flat_slip):
    """Symmetric: long-vol when exp(pred) > premium, else short-vol.
       payoff = bet × (|r| - premium) - cost
    Returns rows: (h, n, mean_payoff, hit%, trades_yr, pnl_yr_pct,
                   pct_long, mean_pred_minus_iv)."""
    out = []
    annual_scale = ANNUAL_HOURS / max(1.0, hours_in_split)
    for h in HORIZONS:
        ph = preds[:, h - 1]
        rh = realized_abs[:, h - 1]
        prem = horizon_premium_log_units(iv_annual, h)
        cost = bid_ask_frac * prem + flat_slip
        # Model says vol > IV when exp(pred) > premium (in same units)
        bet = np.sign(np.exp(ph) - prem).astype(np.float64)
        bet[bet == 0] = 1.0
        payoff = bet * (rh - prem) - cost
        n = int(payoff.size)
        mean_p = float(payoff.mean())
        hit = float((payoff > 0).mean())
        pct_long = float((bet > 0).mean())
        mean_diff = float((np.exp(ph) - prem).mean())
        n_trades_yr = (n * annual_scale) / h
        pnl_yr = mean_p * n_trades_yr * 100.0
        out.append((h, n, mean_p, hit, n_trades_yr, pnl_yr, pct_long, mean_diff))
    return out


def print_strategy_A(label: str, rows):
    print(f'\n{"-"*78}')
    print(f'STRATEGY A real ({label})  Long straddle when pred in top q%')
    print(f'{"-"*78}')
    print(f'{"h":>3}  {"q":>3}  {"n":>5}  {"avg_p%":>9}  {"hit%":>5}  '
          f'{"trd/yr":>7}  {"P&L%/yr":>9}  {"alpha%/yr":>10}')
    rows_sorted = sorted(rows, key=lambda r: r[7], reverse=True)
    for (h, q, n, mp, hit, ty, pnl, alpha) in rows_sorted[:15]:
        print(f'{h:>3}  {q:>3}  {n:>5}  {mp*100:>+8.5f}%  {hit*100:>4.1f}%  '
              f'{ty:>7.0f}  {pnl:>+8.2f}%  {alpha:>+9.2f}%')


def print_strategy_B(label: str, rows):
    print(f'\n{"-"*78}')
    print(f'STRATEGY B real ({label})  Symmetric: long-vol if exp(pred)>IV else short-vol')
    print(f'{"-"*78}')
    print(f'{"h":>3}  {"n":>5}  {"avg_p%":>9}  {"hit%":>5}  {"trd/yr":>7}  '
          f'{"P&L%/yr":>9}  {"%long":>5}  {"E[pred-IV]":>10}')
    for (h, n, mp, hit, ty, pnl, pl, md) in rows:
        print(f'{h:>3}  {n:>5}  {mp*100:>+8.5f}%  {hit*100:>4.1f}%  {ty:>7.0f}  '
              f'{pnl:>+8.2f}%  {pl*100:>4.1f}%  {md*100:>+9.5f}%')


def main():
    args = parse_args()
    cfg = load_config()
    device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
    ckpt = resolve_ckpt(args.ckpt)
    print(f'ckpt   : {ckpt}')
    print(f'split  : test')
    print(f'device : {device}')
    print(f'IV proxy: 30-day rolling realized vol of EURUSD × {VRP_FACTOR} (variance risk premium factor)')
    print(f'           - causal: lookback only; no future leakage')
    print(f'           - this is the standard academic substitute when IV time-series unavailable')
    print(f'           - real EVZ stopped publishing March 2025; test split is Oct 2025 - Apr 2026')
    print()
    if not ckpt.exists():
        print(f'! ckpt not found: {ckpt}')
        sys.exit(1)
    model = load_model(cfg, ckpt, device)
    preds, targets, anchors, anchor_ts, hours, ds = predict_split(cfg, model, device, 'test')
    realized_abs = realized_abs_return(targets)
    print(f'N test samples: {preds.shape[0]:,}   horizons: {preds.shape[1]}   '
          f'span: {hours:.0f} h ({hours/24/30:.1f} months)')

    symbols = list(cfg.section('data').req('symbols'))
    eurusd_idx = symbols.index('EURUSD')
    iv_series = build_iv_proxy_series(ds, eurusd_idx)
    iv_at_anchors = lookup_iv_for_anchors(iv_series, anchor_ts)
    iv_pct_avg = float(iv_at_anchors.mean()) * 100
    iv_pct_min = float(iv_at_anchors.min()) * 100
    iv_pct_max = float(iv_at_anchors.max()) * 100
    print(f'IV proxy at test anchors (annualized %):'
          f'  mean={iv_pct_avg:.2f}%  range=[{iv_pct_min:.2f}, {iv_pct_max:.2f}]')

    # Show typical premiums per horizon
    print()
    print(f'{"h":>3}  premium(IV) % notional   premium(realized) %')
    for h in [1, 2, 6, 12, 24]:
        prem = horizon_premium_log_units(iv_at_anchors, h)
        real_mean = realized_abs[:, h - 1].mean()
        print(f'{h:>3}  {prem.mean()*100:>16.4f}%  {real_mean*100:>20.4f}%')

    # Run both strategies under all cost regimes
    for (regime_name, ba_frac, slip) in COST_REGIMES:
        cost_label = f'{regime_name}  ba={int(ba_frac*100)}%  slip={slip*100:.2f}%'
        print(f'\n\n========== COST REGIME: {cost_label} ==========')
        rows_a = strategy_A_real(preds, realized_abs, iv_at_anchors,
                                  hours, ba_frac, slip)
        print_strategy_A(cost_label, rows_a)
        rows_b = strategy_B_real(preds, realized_abs, iv_at_anchors,
                                  hours, ba_frac, slip)
        print_strategy_B(cost_label, rows_b)

    print('\n' + '='*78)
    print('READING THE NUMBERS')
    print('='*78)
    print('  - These numbers are NET of: implied vol premium, FX-options bid-ask,')
    print('    and per-trade slippage. They are the realistic expected P&L if')
    print('    you actually traded EURUSD straddles via OTC.')
    print('  - Strategy A_real: alpha%/yr is the marginal P&L over taking the')
    print('    same trade EVERY hour (which is itself negative in expectation).')
    print('  - Strategy B_real (symmetric): the model competes head-on with IV')
    print('    pricing. Positive P&L%/yr here = model knows something IV does not.')
    print('  - "% long" near 50% under Strategy B means the model is balanced')
    print('    around IV. Far from 50% means it is systematically biased on')
    print('    one side (typical: model says vol is lower than IV → mostly short).')


if __name__ == '__main__':
    main()
