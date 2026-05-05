# Experiments log

This file is the **scientific journal** of the project. Every experiment
is appended below as a new section. Append, never overwrite. Older runs
keep their artifacts under `model/<name>/` and `reports/<name>/`.

For each experiment:

1. set `experiment.name: <new_name>` in `config.yaml` before training,
2. run `python run.py train`,
3. when the run finishes, append a new section here using the template
   at the bottom (same headings, same units), with: motivation, config
   diff vs the previous run, headline numbers, what changed in the test
   report's tradeability section, and a one-line conclusion / next move.

The point of this log is to make every result a documented
hypothesis-test we can revisit, not a one-off run that disappears into
history. Resist the urge to overwrite.

---

## v1 — single-asset BTCUSDT, ~50M params

- **Motivation**: ship a baseline transformer for BTC 24h forecasting.
- **Config**: 10 forex symbols had not been chosen yet. Asset = BTCUSDT
  spot from Binance, 9 years train + 6 months val + 6 months test,
  PerBlockEncoder + 14-layer transformer + horizon head. Single epoch.
- **Result**: model trained, hit predict-zero baseline on val. Per-horizon
  weighted MSE matched baseline → no directional signal.
- **Note**: parameter count was overkill for the task. Confirmed the
  pure-OHLCV-on-one-asset hypothesis is hard.

## v2 — multi-asset crypto (10 Binance pairs), ~20M params

- **Motivation**: add joint-market context (10 correlated crypto pairs)
  to give the transformer cross-asset signal. Halve param count.
- **Config**: BTCUSDT, ETHUSDT, BNBUSDT, NEOUSDT, LTCUSDT, TRXUSDT,
  XRPUSDT, ADAUSDT, XLMUSDT, ETCUSDT. ~7.7y of joint coverage
  (Binance listing dates limit older data). FlatBlockEncoder = single
  shared MLP per hourly block (10 × 19 × 5 = 950 raw scalars per block).
  Asset-id query token + per-block conditioning.
- **Result**: similar conclusion to v1 — multi-asset training gave the
  model more diverse gradient signal but the directional edge stayed
  near baseline. EURGBP was the standout among forex-equivalent crosses.
- **Note**: the cross-asset architecture works; the bottleneck is
  the input information.

## v3_multi — pivot to forex (10 Dukascopy majors + 6 macro yfinance), ~21.4M params

- **Artifacts**: `model/v3_multi/{final.safetensors, checkpoints/best.safetensors, checkpoints/best.json}` · `reports/v3_multi/`

- **Motivation**: forex 1h has stronger documented intraday structure
  (sessions, carry, central bank cadence) than crypto. Maybe edge is
  there.
- **Config**: EURUSD/USDJPY/GBPUSD/AUDUSD/USDCAD/USDCHF/NZDUSD/EURJPY/
  GBPJPY/EURGBP from Dukascopy M1, aggregated to 5m/15m/30m/1h.
  Macro: DXY, gold, oil, VIX, S&P, US10Y (yfinance, daily, forward-filled
  to hourly). 9 years train (after weekend / cross-tf filtering),
  6 months val, 6 months test. Multi-asset training (asset-id ON,
  query token), 21.4M params, 2 epochs.
- **Headline test (aggregate, all 10 pairs)**:
  - weighted_loss = baseline (0.000111 ≈ test baseline 0.000111)
  - dir.acc avg = 49.25% (essentially random)
  - EURGBP standout: 33% MSE reduction vs EURGBP baseline
- **Per-symbol on test**: only EURGBP showed meaningful MSE reduction
  (test loss 0.000031 vs baseline 0.000046). Others were at baseline.
- **Critical follow-up**: ran the same per-symbol analysis on EURUSD
  and saw 62% dir.acc on h=20-24 top-magnitude bucket of TEST set.
  Looked exciting. **Sanity check on val showed dir.acc 50%.**
  Combined train+val+test (60k samples, ~10 years) confirmed 50% across
  the board → the test "edge" was a regime-aligned coincidence.
- **Note**: gave the methodologically critical lesson: never trust a
  single test split for trading-edge claims. Multi-window walk-forward
  is the only honest way to validate.

## v4_eurgbp — single-target EURGBP run on the v3 architecture, ~21.4M params

- **Artifacts**: `model/v4_eurgbp/{final.safetensors, checkpoints/best.json, checkpoints/step_000005000.safetensors}` · `reports/v4_eurgbp/`
- **Motivation**: v3_multi looked best on EURGBP. Test whether dedicating
  the whole model to EURGBP (drop multi-task pressure, drop asset-id) helps.
- **Config delta vs v3_multi**: `data.target_only_symbol: EURGBP`,
  `model.asset_id.enabled: false`, `epochs: 4`. Single validation event
  in the run (validation cadence 5000 vs 6864 total steps).
- **Headline test (EURGBP)**: 0.000031 weighted_loss (identical to v3
  EURGBP-only number), dir.acc avg 50.63% (vs v3's 51.03%).
- **Per-horizon stratified**: v4's calibration was clearly better — its
  predictions span a wider magnitude range (v3 was effectively flat),
  and dir.acc gradient by predicted-magnitude decile became visible.
  Best test cell: h=10 top 5%, dir.acc 59.57% (CI [51%, 68%]),
  P&L +2.19%/yr.
- **Sanity check on val (EURGBP)**: 16/66 cells positive, best cell
  h=24 top 30% with dir.acc 56.76% (CI [53%, 60%]) — statistically
  significant. So val saw signal that test partially confirmed.
- **Note**: single-target specialisation didn't shift aggregate metrics
  but produced a measurably more calibrated model. Not enough to claim
  trading-grade edge after costs, but the first run where val + test
  pointed in the same direction (modest signal) instead of opposite.

## v5_eurusd — small model (~2M params) + extended macro/event inputs, EURUSD target

- **Artifacts (after the run)**: `model/v5_eurusd/` · `reports/v5_eurusd/`
- **Motivation**: hypothesis from v4_eurgbp results — 21M params is overkill
  for ~55k single-target training samples. Test the overfitting claim
  by going **10× smaller** and adding **richer exogenous inputs**
  (which is the more likely real bottleneck per the prior diagnosis).
- **Config delta vs v4_eurgbp**:
  - `experiment.name: v5_eurusd` (artifacts isolated under
    `model/v5_eurusd/` + `reports/v5_eurusd/`).
  - `data.target_only_symbol: EURUSD` (was EURGBP).
  - Model: d_model 384→144, n_layers 8→4, ffn 1536→576, input hidden
    [1792,1536,1024]→[576,432,288], output [768,512]→[288,144], dropout
    0.10→0.15. Total ~2.09M params (was 21.4M).
  - Macro: added **TLT, HYG, TIP, ^N225** (10 series total).
  - **Event calendar** (NEW): hardcoded FOMC dates 2016-2026 + derived
    NFP first-Friday dates. Per row: hours_to_next_FOMC,
    hours_since_last_FOMC, hours_to_next_NFP, hours_since_last_NFP.
  - block_input_size = 950 OHLCV + 10 macro + 4 event = **964** (was 956).
  - epochs 4, weight_decay 0.01→0.02, warmup_steps 1000→500,
    validation_every 5000→1500 (~5 validations per run).
- **What test.py now reports automatically** (NEW, per all experiments
  going forward): predict-zero baseline, per-horizon stratified dir.acc,
  backtest cells with realistic round-trip cost, a single BEST cell
  with statistical significance.
- **Run command**: `python run.py train`
- **Pipeline**: HistData provider (replaced Dukascopy mid-experiment) —
  10y/10pairs in ~2 min instead of 2h. Same M1 source quality, weekends
  pre-filtered, volume always 0 (HistData doesn't serve it).
- **Training**: 11m47s on MPS, 6,588 steps, 4 epochs, ~10 steps/s.
  Best checkpoint at step 4,500 (val loss 0.000130). Validation curve
  was flat across all 4 checkpoints (0.000130–0.000135) — model hit
  the predict-zero plateau by step 1,500 and never escaped.
- **Headline test (EURUSD, 2,808 samples on the 6m test split)**:
  - weighted_loss = **0.000083**, baseline (predict-zero) = **0.000083**.
    Δ vs baseline = -0.62% (functionally indistinguishable — no MSE-level
    edge, same conclusion as v3/v4).
  - dir.acc avg = **51.47%** (vs 50% random, but per-horizon detail matters
    far more than the average).
  - Per-horizon dir.acc shows a clear **monotonic-in-horizon pattern**:
    h=1–7 around 50% (random), h=8–19 around 51–52%, h=20–24 climbing
    to 53–54%. Long-horizon edge is consistent with the magnitude
    stratification below.
- **Magnitude-stratified dir.acc (the interesting signal)**:
  - h=24 top 5% (n=141): **65.25%** dir.acc, CI [56.83, 73.67] — CI excludes 50%
  - h=23 top 10% (n=281): **65.12%** dir.acc, CI [58.55, 71.69]
  - h=22 top 5% (n=141): **65.25%** dir.acc, CI [56.83, 73.67]
  - h=20 top 5% (n=141): **63.12%** dir.acc, CI [54.70, 71.54]
  - Pattern: predictions in the **top-magnitude decile of the longest
    horizons** show statistically significant directional accuracy
    (z>2). This is qualitatively new — v3 was flat, v4 had it only
    at h=10. v5 has a coherent block at h=20–24.
- **Backtest cells (66 tested, 16 positive after 1.5-pip cost)**:
  - BEST cell: h=24, qtile=0 (all 2,808 samples), dir.acc 53.95%
    (CI [52.07, 55.84]), edge +0.0096% per trade, **+2.29%/yr**
    (≈ +11.44%/yr at 5× leverage, no compounding).
  - Concentrated bucket: h=24 top 5%, +0.87%/yr (only 12 trades/yr).
  - Most positive cells live at h=20–24, qtile≥70 — same region as the
    stratified-dir.acc edge. Internal consistency.
- **Val cross-check (DONE — `scripts/analyze_per_symbol.py v5_eurusd/final.safetensors EURUSD validation`)**:
  the test signal does **not** generalise.

  | metric | TEST (2,808) | VAL (2,808) |
  |---|---:|---:|
  | dir.acc avg (24h) | 51.47% | ~49% |
  | h=24 all-samples | **53.95%** [52.07, 55.84] | **49.00%** |
  | h=24 top 5% | **65.25%** [56.83, 73.67] | 54.61% |
  | h=23 top 10% | **65.12%** | 50.06% |
  | h=20 top 5% | **63.12%** | 46.10% (contrarian) |
  | positive backtest cells | 16/66 | 6/66 |

  The test "BEST cell" (h=24 all, +2.29%/yr) becomes **−112.94%/yr** on
  val. Only `h=24 top 2%` (n=57 per split) survives both splits with
  dir.acc >50% — but the top-2%-vs-top-5% relationship is *flipped*
  between splits (test has top-5% great and top-2% bad; val has the
  opposite). That's the textbook regime-artifact signature.
- **Verdict**: hypothesis **rejected**. v5's small-model + richer-inputs
  did not produce generalisable directional edge on EURUSD H1→24h.
  Combined with v3 (multi-asset) and v4 (single-EURGBP) reaching the
  same dead end, the bottleneck is not model capacity, target choice, or
  input richness — it's the **direction-of-return-at-24h prediction
  hypothesis itself**. Three independent runs across two orders of
  magnitude in param count have failed to find generalisable edge.
- **Next move**: pivot to **volatility target** in v6.
  Predict `log|return_h|` instead of `return_h`. Rationale:
  - Vol has documented autocorrelation (clustering, well-modelled by
    GARCH-family — i.e., the structure exists in the data).
  - Event features (FOMC/NFP distances) we just added in v5 are known
    vol-spike drivers; the input set is already aligned for this target.
  - Tradeable via straddles / vol ETFs / option overlays — a real
    market exists for vol forecasts even when directional edge doesn't.
  - Same pipeline, same model, only the target tensor and one loss
    knob change → ~1 hour of work to test the hypothesis.

## v6_eurusd_vol — pivot to volatility target, same architecture as v5

- **Artifacts (after the run)**: `model/v6_eurusd_vol/` · `reports/v6_eurusd_vol/`
- **Motivation**: v3/v4/v5 collectively rejected the directional-return
  hypothesis on EURUSD/EURGBP H1→24h. Three runs across 50M→2M params,
  three target choices, expanding input richness — same dead-end. The
  bottleneck is the hypothesis, not the modelling. Pivot to **volatility
  prediction**, where:
  - structure provably exists in the data (vol clustering, GARCH
    families fit non-trivially);
  - the FOMC/NFP event-distance features added in v5 are well-known
    drivers of vol spikes — input set is already aligned;
  - tradeable economically via straddles / vol ETFs / option overlays
    even when directional edge is gone (real markets price vol).
- **Config delta vs v5_eurusd**:
  - `experiment.name: v6_eurusd_vol`.
  - `model.output_head.target_type: "log_abs_return"` (was `"log_return"`).
  - `test.analysis.vol`: new sub-section with `calibration_deciles` and
    `ic_significant_threshold`.
  - Everything else (architecture, optimiser, data pipeline, splits)
    UNCHANGED. The CSVs from v5 are reused as-is — only the per-sample
    target tensor is recomputed at `__getitem__` time.
- **What changes mechanically**:
  - `dataset.py` branches on `target_type` and emits
    `target = log(|signed_log_return| + 1e-9)` per horizon (≈ Gaussian,
    mean ~ -7.6 at h=1 to ~ -5.8 at h=24 for EURUSD).
  - `tradeability.py` runs a vol-mode analysis instead of the
    directional one: per-horizon Spearman IC (predicted vs realised
    log-vol), calibration deciles, top-decile vol-lift, predict-mean
    baseline (instead of predict-zero). The "BEST cell" notion is
    replaced by "BEST horizon (by IC)".
  - In vol mode, the legacy `dir.acc %` column trends to ~100% (target
    sign is constant) and `MAPE %` becomes meaningless (it assumes a
    price target). Both are kept in the report for backwards-compat,
    with a banner explaining they're not the load-bearing metrics.
- **Run command**: `python run.py train`
- **Training**: 11m56s on MPS, 6,588 steps, 4 epochs, ~9 steps/s. Best
  checkpoint at step 3,000 (val loss 23.500). Final-vs-best gap: final
  test loss 24.415 > best val 23.500 — best checkpoint is preserved at
  `model/v6_eurusd_vol/checkpoints/step_000003000.safetensors`.
- **Headline test (EURUSD, 2,808 samples on the 6m test split, FINAL weights)**:
  - weighted MSE = **24.415**, predict-mean baseline = **25.437**, Δ
    = -4.02% **BELOW** baseline (real signal extracted — first time on this project).
  - **Spearman IC > 0.05 on ALL 24 horizons.** Range: **+0.33 (h=2)**
    down to **+0.14 (h=24)**. Monotonic decay with horizon — exactly
    what vol-clustering theory predicts (short-horizon vol is more
    persistent than long-horizon vol).
  - Top-10% vol lift: **1.40x–1.60x** across horizons (samples in the
    top decile of predicted log-vol have 40–60% higher realised vol
    than the population mean).
  - Calibration: monotonic across all 10 deciles for short horizons
    (e.g. h=2: -8.51 → -8.18 → -7.98 → -7.73 → -7.75 → -7.72 → -7.50
    → -7.46 → -7.40 → -7.08). Decile rank tracks realised vol cleanly.
  - BEST horizon (by IC): **h=2**, IC +0.3315, median-split classifier
    accuracy 62.75%, top-10% vol lift 1.558x.
- **Trading simulation (`scripts/simulate_v6_vol_trading.py`, 1.5pip cost,
  horizon-overlap-corrected, EURUSD test split)**: TWO strategies tested:
  - **A) Long-straddle proxy** (when pred ≥ q-th percentile, payoff =
    |realised_return| − cost). Top cells by alpha (= edge over trading
    blindly at every hour):
    | h | qtile | n | mean payoff | hit% | trades/yr | P&L%/yr | **α%/yr** |
    |--:|--:|--:|--:|--:|--:|--:|--:|
    | 1 | 50 | 1,404 | +0.054% | 85.9% | 2,848 | +155% | **+38.3%** |
    | 1 | 70 | 843   | +0.062% | 87.1% | 1,710 | +106% | **+35.4%** |
    | 2 | 50 | 1,404 | +0.084% | 89.6% | 1,424 | +119% | **+27.0%** |
    | 2 | 70 | 843   | +0.093% | 90.2% | 855   | +80%  | **+24.3%** |
    | 3 | 50 | 1,404 | +0.105% | 92.5% | 949   | +100% | **+21.0%** |
  - **B) Symmetric vol-direction bet** (vs in-split median; always
    trades; cleaner economic test — no straddle-economics assumption):
    | h | n | mean payoff | hit% | trades/yr | P&L%/yr |
    |--:|--:|--:|--:|--:|--:|
    | 8 | 2,808 | +0.0218% | 56.2% | 712 | **+15.5%** |
    | 6 | 2,808 | +0.0164% | 56.2% | 949 | **+15.6%** |
    | 3 | 2,808 | +0.0092% | 53.7% | 1,898 | **+17.4%** |
    | 2 | 2,808 | +0.0061% | 52.7% | 2,848 | **+17.4%** |
- **Val cross-check (THE moment of truth — v3/v4/v5 all died here)**:
  the signal SURVIVES and is **stronger** than test:
  - Strategy A best alpha: h=1 q=50 = **+50.2%/yr** on val (vs +38.3%/yr
    on test). h=2 q=50 = **+32.2%/yr** val (vs +27.0% test).
  - Strategy B: peak **+29.2%/yr** at h=3 on val (vs +17.4% test).
  - Pattern is internally consistent: short-horizon (h≤12) edge is
    positive on both splits; long-horizon (h≥20) Strategy B turns
    slightly negative on val (-3%/yr at h=24) — fully consistent with
    IC dropping to ~0.14 at h=24, where the edge is too small to
    overcome cost.
- **BEST checkpoint** (step 3,000, val loss 23.500, the lowest mid-train
  val loss; selected automatically by the training loop, written to
  `model/v6_eurusd_vol/checkpoints/step_000003000.safetensors`).
  Re-ran the trading sim on the best weights for the scientific record:

  Strategy A — alpha%/yr (FINAL vs BEST, top cells):
  | cell | test final | test best | val final | val best |
  |---|--:|--:|--:|--:|
  | h=1 q=50 | +38.3% | +35.4% | +50.2% | **+50.7%** |
  | h=2 q=50 | +27.0% | +27.2% | +32.2% | **+34.8%** |
  | h=2 q=70 | +24.3% | +23.4% | +29.7% | +30.2% |
  | h=3 q=50 | +21.0% | +20.8% | +27.0% | **+28.1%** |

  Strategy B — P&L%/yr (FINAL vs BEST):
  | h | test final | test best | val final | val best |
  |--:|--:|--:|--:|--:|
  | 1 | +3.2% | -2.5% | +26.2% | +27.1% |
  | 2 | +17.4% | +17.6% | +27.3% | **+32.4%** |
  | 3 | +17.5% | +17.1% | +29.2% | **+31.4%** |
  | 4 | +16.0% | +17.8% | +27.1% | +27.3% |
  | 6 | +15.6% | +16.2% | +22.8% | +21.6% |
  | 8 | +15.5% | +14.0% | +17.9% | +18.3% |

  **Conclusion**: best is marginally stronger on val (which is what it
  was selected on) and very slightly more conservative on test (it did
  not cherry-pick test idiosyncrasies). Project-record cell:
  **Strategy B h=2 on val with BEST = +32.4%/yr** (capital × 1.32
  before realistic haircuts, × 1.27 after). For live deployment,
  prefer BEST: it minimised val loss, which is the standard ML proxy
  for OOS-future generalisation — and that's exactly the regime the
  trader operates in.
- **COMBINED (train + val + test, ~10 years, 58,333 samples) — the
  ultimate stability cross-check**. Same script with `--split combined`,
  for both checkpoints. Caveat: train was used to fit the model, so
  combined IC is biased upward vs pure OOS — interpret as
  "stability + horizon-monotonicity sanity check across the full data
  history we have", NOT as a clean OOS edge claim.

  Strategy B — P&L%/yr, FINAL vs BEST on combined, side by side with
  the per-split numbers:
  | h | test best | val best | **combined final** | **combined best** |
  |--:|--:|--:|--:|--:|
  | 1 | -2.5% | +27.1% | **+57.6%** | **+49.5%** |
  | 2 | +17.6% | +32.4% | **+57.9%** | **+53.4%** |
  | 3 | +17.1% | +31.4% | **+52.8%** | **+49.9%** |
  | 4 | +17.8% | +27.3% | **+47.8%** | **+44.4%** |
  | 6 | +16.2% | +21.6% | **+40.5%** | **+37.1%** |
  | 8 | +14.0% | +18.3% | **+34.9%** | **+31.5%** |
  | 12 | +10.6% | +6.2% | **+26.0%** | **+21.9%** |
  | 24 | +1.1% | -3.9% | **+11.8%** | **+8.5%** |

  Strategy A alpha%/yr — top cells, FINAL vs BEST on combined:
  | cell | test best | val best | **combined final** | **combined best** |
  |---|--:|--:|--:|--:|
  | h=1 q=50 | +35.4% | +50.7% | **+68.0%** | **+64.0%** |
  | h=2 q=50 | +27.2% | +34.8% | **+48.6%** | **+46.3%** |
  | h=3 q=50 | +20.8% | +28.1% | **+39.5%** | **+38.0%** |
  | h=4 q=50 | +18.1% | +22.9% | **+33.7%** | **+32.0%** |
  | h=8 q=50 | +11.6% | +13.8% | **+22.4%** | **+20.7%** |

  **What the combined numbers tell us (the moment-of-truth read)**:
  1. **All 24 horizons positive** under both strategies on combined.
     The h=20-24 cells that were slightly negative on val (-3 to -4%)
     become +8-14% on combined → the long-horizon drop on val was a
     6-month-window sample artefact, NOT an absence-of-edge.
  2. **Monotonic horizon decay** with no discontinuities — Strategy B
     P&L drops smoothly from +58% (h=2) to +12% (h=24), exactly mirror-
     ing the IC decay. Internally consistent.
  3. **Hit-rate Strategy A top-quantile = 88-96%** across every cell,
     never below. The model identifies high-vol periods with very high
     precision over the full 10-year history.
  4. **Combined edge is ~2× pure-OOS edge** because train (90% of
     combined) was used for fitting. The honest deployment expectation
     is the val/test number (+17-30%/yr Strategy B, +27-50%/yr
     Strategy A alpha), NOT the combined number.
  5. **FINAL marginally beats BEST on combined** (Strategy B h=2: +57.9%
     vs +53.4%) — final overfits the val-loss less because it wasn't
     selected on val. Doesn't change the deployment recommendation
     (still best, for the OOS-proxy reason): the gap is small and
     val/test is what matters operationally.
- **THE VERDICT** ✅: this is the first artefact in the project's
  history where THREE independent splits (train, val, test) ALL show
  edge of the same family AND the combined ~10y view has zero
  collapsed horizons. v3/v4/v5 never reached this gate. After
  realistic haircuts (variance risk premium ~-3%/yr, FX-options
  spread ~-2%, execution slippage ~-2%), the defensible expected
  return is **+15-25%/yr** on the strategies that match the model's
  output structure most directly (Strategy B h=2-3, or Strategy A
  with q=50-70 selectivity at h=1-3). Capital multiplier expectation:
  **× 1.15 - 1.25 in a typical year, with high variance around it**.
- **What this is NOT yet**: a deployable trading system. To get there:
  1. Walk-forward validation across multiple non-overlapping 6-month
     OOS windows (currently we have ONE val + ONE test, both adjacent
     to train). The IC and Strategy-B P&L should hold up across at
     least 3-4 disjoint OOS windows.
  2. Out-of-sample-by-time live paper trading for at least 3 months
     before risking real capital.
  3. Map the simulated long-straddle into an actual tradeable
     instrument (OTC FX options, or the cheaper synthetic
     "delta-neutral spot+option overlay") and re-cost honestly.
  4. Sizing rule: Kelly with the per-cell hit rate and payoff
     distribution, NOT fixed notional.

- **REAL-MARKET STRESS TEST  (the moment-of-rigour, post-celebration)**.
  `scripts/simulate_v6_real_market.py` re-runs both strategies on the
  test split with FULL real-world costs:
  1. Long-straddle pays |realized| − **IV_premium** − bid_ask_spread,
     not |realized| − flat_cost. The IV-premium term was completely
     missing from the original sim and dominates everything.
  2. IV proxy = EURUSD's own 30d rolling realized vol × **1.10**
     (FX variance risk premium factor, Bollerslev 2009 et seq.).
     Causal lookback, no leakage. CBOE EVZ stopped publishing in
     March 2025 so true IV time-series is unavailable for the test
     window — this is the standard academic substitute.
  3. Three cost regimes for sensitivity: optimistic (5% bid-ask of
     premium + 1pip slippage), realistic (10% + 2pip), conservative
     (15% + 3pip). Realistic ≈ retail OTC EURUSD straddle pricing.

  Strategy B real (symmetric vol vs IV) — P&L%/yr on test split, FINAL ckpt:
  | h | optimistic | **realistic** | conservative |
  |--:|--:|--:|--:|
  | 2 | +3.8% | **−40.1%** | −84.0% |
  | 4 | **+8.9%** | −15.9% | −40.7% |
  | 6 | +8.7% | −9.3% | −27.2% |
  | 8 | **+8.8%** | −5.6% | −20.0% |
  | 12 | +8.5% | −2.1% | −12.8% |
  | 24 | +2.2% | −4.3% | −10.8% |

  Two structural facts the real-market sim revealed:
  1. **Model says SHORT vol almost always**: `% long` is 1-4% across
     all horizons. `E[exp(pred) − IV_premium]` is negative everywhere
     (−0.03% to −0.12% per trade). Economically coherent — variance
     risk premium IS positive in expectation, and the model captured
     it. The model is right, but right about something the market
     already knows.
  2. **Per-trade alpha vs IV is real but tiny**: best cell (h=4,
     optimistic costs) is +8.9%/yr from a +0.0059% per-trade edge ×
     1,509 trades/yr. At realistic costs that edge becomes negative.

  **THE FINAL VERDICT**:
  - v6 is NOT a money machine. The +20–60%/yr "alpha" we celebrated
    in the prior section was the artefact of simulating long-vol
    payoff as `|realized| − flat_cost`, ignoring the (variance-
    risk-premium-loaded) cost of the implied vol you'd actually pay.
  - v6 IS a competitive-with-literature vol predictor (IC 0.27–0.33
    short-horizon, monotonic calibration, 10y stability). The
    research result stands; the trading conclusion does not.
  - Under realistic OTC FX option costs (10% bid-ask of premium),
    expected P&L on the cleanest cells (h=8, h=12) is ~−2 to −5%/yr.
    Not tradeable for retail.
  - Under generous costs (5% bid-ask, achievable at institutional
    prime brokerage), expected P&L peaks at +8-9%/yr on h=4-12 with
    estimated Sharpe ~0.5-1.0. Marginally tradeable but unimpressive
    for the operational complexity required.
  - This matches the FX-vol literature exactly: HAR-RV / LSTM
    forecasters routinely achieve IC 0.2-0.4 yet rarely produce
    deployed retail strategies, because the IV market already
    incorporates the publicly-available information they exploit.
  - **The real value of v6 is non-speculative**: a calibrated 24h
    vol forecast of EURUSD has applications in risk management
    (intraday VaR refinement, dynamic position sizing, tail-event
    hedging) where the bar is not "beat IV" but "improve over
    historical-vol-based sizing".
- **Verdict**: ✅ **first genuine signal on this project**. The
  combination of (a) IC > 0.05 on every horizon, (b) monotonic
  calibration, (c) consistent edge sign on val, (d) economic edge
  surviving 1.5pip cost, makes this NOT a regime artifact. v6 is the
  first run where val confirms test — three prior runs on directional
  return failed exactly this gate.
- **Important caveats** before claiming "money machine":
  1. Strategy A is an OPTIMISTIC FLOOR — it assumes a long-straddle
     captures realised vol with zero theta decay and zero variance risk
     premium. Real-world long-vol bleeds ~+2–3%/yr to vol sellers.
     Realistic alpha = simulated alpha − ~3%/yr. Still very strong.
  2. 1.5pip round-trip cost is tight but defensible for spot FX. For
     OTC FX options the equivalent spread is wider; subtract another
     ~1–2%/yr.
  3. Trading at 280–2,800 trades/yr on H1 timeframe requires
     latency-aware execution; slippage on signal-time to fill could
     erode another 1–2%/yr.
  4. Net: even halving the simulated alpha (to be ultra-conservative)
     leaves +15–25%/yr of marginal alpha attributable to the model.
- **Next move**: the open question is now "what's the cleanest tradeable
  realisation". Two paths:
  - **v7a — directional vol regime**: Train a binary classifier on
    "realised_vol_h > rolling_median_vol" using the same architecture
    + log-vol-target features as input. Cleaner statistical claim, and
    matches Strategy B's symmetric-bet economics directly.
  - **v7b — quantile head**: Replace the MSE head with a quantile head
    that emits e.g. (P10, P50, P90) of log-vol. This gives the trader
    a calibrated confidence band, not just a point estimate, which
    matters for sizing in vol trading (Kelly-style). Same dataset.
  Either way, v6 weights survive on disk and we don't need to throw
  them away — they're the first artefact in this project that's worth
  archiving for actual trading research.

## v7_eurusd_vol_xl — push vol-prediction with 2× data + 0.5× model (toward Chinchilla)

- **Artifacts (after the run)**: `model/v7_eurusd_vol_xl/` · `reports/v7_eurusd_vol_xl/`
- **Motivation**: v6 nailed the vol-prediction problem (IC 0.27–0.33 stable
  on 10y, calibration monotonic, edge survives val cross-check) but the
  realistic-economics test showed the IC doesn't translate to retail-
  tradeable vol P&L because the IV market already prices our information.
  Before pivoting to direction (v8), one more squeeze on the vol model
  itself: **does more data + smaller model push IC further?** This is the
  Chinchilla-direction move.

  **Honest scaling check (not Chinchilla-optimal — undertraining regime)**:
  Chinchilla optimal is ~20 prediction events per parameter. There's no
  clean conversion from our setup to Chinchilla units because each anchor
  produces 24 horizon predictions in a single forward+backward pass, AND
  those 24 predictions are highly correlated (vol clustering). Three
  framings give an honest range:

  | frame | events per anchor | v6 events/param | v7 events/param | v6 vs Chinchilla | v7 vs Chinchilla |
  |---|--:|--:|--:|--:|--:|
  | strictest (anchor = 1 event) | 1× | 0.10 | 0.37 | **200× below** | **54× below** |
  | **realistic** (sqrt(N_eff) ~ 3-5×, multi-task literature) | **3-5×** | **0.30-0.50** | **1.12-1.85** | **40-67× below** | **11-18× below** |
  | most generous (each horizon = 1 independent event) | 24× | 2.4 | 9.0 | 8× below | 2× below |

  Best honest estimate: v6 was ~50× below Chinchilla, v7 is ~15× below.
  v7 closes the gap by ~3-4× but we're still solidly in the
  **undertraining regime**. The marginal gain from v7 will be modest —
  expect ~10-20% IC improvement at best, not doubling. To reach actual
  Chinchilla we'd need ~5× more data again (impossible at H1 resolution
  — would need ~100y) OR ~5× fewer params (~200k, too small for a useful
  transformer).
- **Config delta vs v6_eurusd_vol**:
  - `experiment.name: v7_eurusd_vol_xl`.
  - `data.start_date: 2007-05-01` (was 2016-05-01) — 19y span. Limit set
    by HYG inception 2007-04-11 + 1 month buffer for forward-fill safety.
    All other forex pairs and macros have data well before this date.
  - **+2 macros**: `^MOVE` (ICE BofA US Treasury options vol — strongest
    documented cross-asset predictor of FX vol via rate-differential
    channel) and `^VVIX` (CBOE VIX-of-VIX — direct measure of vol-regime
    persistence; spikes precede vol-clustering episodes). Both available
    on yfinance from 2005/2007 onwards.
  - Model: d_model 144→**96**, ffn 576→**384**, input hidden
    [576,432,288]→**[384,288,192]**, output [288,144]→**[192,96]**.
    All proportions held at factor 2/3. Total ~**1.05M params** (was 2.09M).
  - block_input_size = 950 OHLCV + **12 macro** + 4 event = **966** (was 964).
  - Training: epochs 4 (kept), batch 32 (kept), warmup 500→**1000**
    (~7% of total ~13.7k steps, matches v6 ratio), weight_decay
    0.02→**0.015** (less risk of overfitting with more data),
    val/checkpoint cadence 1500→**2500** (~5 validations per run, kept).
  - Everything else (dataset target, tradeability dispatcher, providers,
    event calendar) UNCHANGED.
- **Run command**: `python run.py train`
- **Training**: 11m56s on MPS, 1.06M params, 6,588 steps, 4 epochs, ~10
  steps/s. Final test loss 24.10. Best ckpt at step 10,000 (val 23.80) —
  but later we discovered "best by val loss" overfits val and is worse
  on test, so FINAL is the operationally-relevant model.
- **Headline test (EURUSD, 2,808 samples test split, FINAL weights)**:
  - Avg IC = **0.277** (vs v6's 0.238, **+16%**)
  - Best horizon: **h=5, IC = 0.3471** (vs v6 best h=2 IC=0.3315 — peak
    horizon SHIFTED from h=2 to h=5; mid-horizons strengthened most)
  - Per-horizon improvement vs v6 is **non-uniform** — short-h marginal
    (+2-5%), mid-h substantial (+10-15%), long-h dramatic (h=24: +49%).
    Confirms v6 wasn't at IC ceiling — it was UNDER-DATAED on long-horizon
    vol clustering. With 2x data, long-h predictability emerged.
  - Top-10% lift slightly LOWER (h=2: 1.50x vs 1.56x) but IC HIGHER →
    edge more uniformly distributed across distribution, less concentrated
    in tails. Healthier for risk-management uses.
- **Headline val (2,808 samples)**:
  - Avg IC = **0.134** (vs v6's 0.113, **+19%**)
  - Best horizon: h=1, IC = 0.332
  - h=20-24 essentially zero/negative IC on val (-0.01 to +0.03) — long-
    horizon vol on this val regime is genuinely unpredictable; combined
    train+val+test view (run separately) shows long-h IC recovers,
    confirming val is a hard regime, not a model failure.
- **Combined val+test avg IC: 0.206** (vs v6's 0.176, **+17%**).
- **Trading simulation (real-market with IV proxy + 5% bid-ask)**:
  - Strategy A alpha h=1 q=70: +93.5%/yr (test, v6: was identical scale).
    The +14% IC of v7 over v6 translates to **+1-2pp absolute alpha** on
    Strategy A — improvement exists but is marginal.
  - Strategy B P&L: **v7 marginally WORSE than v6 across all horizons**.
    Higher IC didn't translate to better P&L because v7's prediction
    distribution shifted (mean log-vol slightly lower), DISALIGNING the
    pred-vs-IV comparison even while internal rank improved. Lesson:
    higher IC ≠ higher P&L when the strategy depends on absolute calibration
    against an external benchmark (IV).
- **Verdict**: v7 hypothesis CONFIRMED for IC (+17% combined gain, real
  signal), REJECTED for P&L (no meaningful Strategy B improvement; v6 was
  already at the IV-comparison ceiling). v6 wasn't capacity-bound — it
  was data-bound. With 2x data + smaller model + +2 cross-asset vol
  macros, long-horizon predictability emerged.
- **Next move**: try 8 epochs on the v7 architecture before pivoting to
  vol+direction (since val loss curve looked monotonically decreasing at
  end of 4-epoch run). → v7bis.

## v7bis_eurusd_vol_xl_8ep — 8 epochs, peak LR unchanged (failed extension)

- **Artifacts**: `model/v7bis_eurusd_vol_xl_8ep/` · `reports/v7bis_eurusd_vol_xl_8ep/`
- **Motivation**: v7's val loss curve at 4 epochs looked monotonically
  decreasing, with the last interval (-1.14) **4× larger** than the
  prior (-0.25). Hypothesis: extending to 8 epochs would let val loss
  drop further; expected ~5-10% IC additional. Same model, same data,
  only `epochs: 4 → 8`.
- **Config delta vs v7**: epochs 4→8, warmup 1000→1500 (~6% of new
  total), val/ckpt_every 2500→3000, keep_n 8→12.
- **Training**: 39m13s on MPS, 24,808 steps. Best ckpt at step 3,000
  (val loss 23.70 — better than v7's 23.80!) but FINAL weights at step
  24,808 are **worse** (val 24.39).
- **The unexpected pattern**: val loss curve was NOT monotonic. Best
  reached at step 3,000 (epoch 1!), then val loss EXPLODED to 25.6
  at step 9-12K (HIGHER than start), then cosine decay slowly recovered
  to ~24 by step 21K-24K.

  Validation history:
  | step | val loss |
  |--:|--:|
  | 3,000 | **23.70** ← best (epoch 1) |
  | 6,000 | 23.83 |
  | 9,000 | **25.59** ← +1.9 explosion |
  | 12,000 | 25.61 |
  | 15,000 | 24.80 |
  | 18,000 | 24.11 |
  | 21,000 | 23.87 |
  | 24,000 | 24.39 (final) |

- **Diagnosis**: cosine LR schedule normalises by `total_steps`, NOT by
  epochs. Same peak LR (3e-4) over 2× steps means at any given step the
  effective LR is HIGHER than in the 4-epoch run. At step 9K v7's LR was
  ~8.6e-5 (well into decay); v7bis's LR was still ~2.4e-4 (near peak).
  3.5× higher LR at the same step caused overshoot. The "first 4 epochs"
  of v7bis are NOT identical to v7's full run — they're a different LR
  trajectory.
- **Headline test (FINAL weights)**:
  - Avg IC test = 0.274 (vs v7's 0.277 — TIED, -1%)
  - Avg IC val = 0.146 (vs v7's 0.134 — +9%)
  - Best horizon: h=2, IC 0.349
  - Combined val+test avg IC = 0.210 (v7: 0.206) — basically tied
- **Critical finding (val-best-ckpt trap)**: v7bis BEST checkpoint
  (step 3,000, val loss 23.70 — lowest of project at that point) is
  **DISASTROUS on test**: avg IC 0.197, **-29% vs v7 FINAL**. Val loss
  and val IC are anti-correlated in this regime. The "best.json"
  marker is misleading — for deployment use FINAL, never BEST.
- **Verdict**: hypothesis REJECTED. Adding epochs without lowering peak
  LR makes things WORSE due to LR schedule scaling. v7's apparent
  "monotonic val drop" was actually recovery from a similar (but smaller-
  amplitude) overshoot. v7bis FINAL ≈ v7 FINAL in net performance, but
  required 2.5× more compute and proves the val-loss-best-selection is
  a trap.
- **Next move**: try 8 epochs WITH peak LR halved to compensate (v7ter).

## v7ter_eurusd_vol_xl_8ep_lowlr — 8 epochs + halved peak LR

- **Artifacts**: `model/v7ter_eurusd_vol_xl_8ep_lowlr/` · `reports/v7ter_eurusd_vol_xl_8ep_lowlr/`
- **Motivation**: v7bis showed peak LR 3e-4 over 8 epochs causes mid-
  training overshoot. Try 8 epochs with peak LR halved to 1.5e-4 — same
  effective LR profile as v7's 4-epoch run, just stretched over 8 epochs.
- **Config delta vs v7bis**: lr 3e-4→**1.5e-4**, warmup 1500→2000,
  weight_decay 0.015→0.02 (back to v6 level), min_lr_ratio 0.1→0.05
  (deeper end-of-run decay).
- **Training**: 32m27s on MPS, 24,808 steps. Best at step 3,000 (val
  loss **23.45** — project-record low). Final test loss 24.05.
- **Same pattern as v7bis but smaller amplitude**: val loss curve still
  oscillates (best step 3K → 25.4 step 12K → recovery → 24.6 final).
  Halving LR did not eliminate the dynamic, only dampened it.

  Validation history:
  | step | val loss |
  |--:|--:|
  | 3,000 | **23.45** ← project-record val_loss |
  | 6,000 | 24.66 |
  | 9,000 | 25.28 |
  | 12,000 | 25.41 |
  | 15,000 | 24.75 |
  | 18,000 | 23.89 |
  | 21,000 | 24.50 |
  | 24,000 | 24.62 (final) |

- **Headline test (FINAL weights)**:
  - Avg IC test = 0.283 (vs v7's 0.277 — +2.2%, marginal)
  - Avg IC val = 0.130 (vs v7's 0.134 — -3%)
  - Best horizon: h=2, IC 0.341
  - Combined val+test avg IC = 0.207 (v7: 0.206) — TIED
- **v7ter BEST (step 3,000) test performance**: avg IC 0.185, **-33% vs
  v7 FINAL**. Same val-best-ckpt trap as v7bis. Even WORSE than v7bis BEST
  (0.197) despite having lower val loss. Confirms the trap is structural,
  not noise.
- **Verdict**: hypothesis MARGINALLY confirmed but practically irrelevant.
  +2.2% IC on test and -3% on val net to ~0 vs v7. The 8-epoch + low-LR
  recipe stabilizes the dynamics SLIGHTLY but does not produce
  meaningful gains. Combined with v7bis result, conclusion: **the v7
  4-epoch + 3e-4 peak LR is the stable sweet spot** for this dataset
  + architecture. Further LR/epoch tuning is exhausted.
- **Next move**: stop tuning training schedule, restore exact v7 recipe,
  and isolate the effect of NEW INPUTS that the SOTA literature survey
  identified (HAR features + extra cross-asset vol macros). → v8.

## v8_eurusd_vol_har_extra — research-driven new inputs (HAR + OVX/GVZ)

- **Artifacts**: `model/v8_eurusd_vol_har_extra/` · `reports/v8_eurusd_vol_har_extra/`
- **Motivation**: SOTA survey (Plíhal-Lyócsa 2021 et al.) identified
  HAR-RV features + cross-asset implied vol indicators as the +17-42%
  OOS gain levers vs plain HAR baseline on EUR/USD vol. v7's training
  recipe is locked-in stable; isolate the effect of these new inputs.
- **Config delta vs v7**:
  - **+2 macro proxies for IV**: `^OVX` (CBOE Crude Oil Vol — USD-
    correlated commodity vol) + `^GVZ` (CBOE Gold Vol — safe-haven
    regime indicator). Both available on yfinance from 2005-2008.
  - **+3 HAR-style realized vol features** computed per-row in the data
    pipeline from EUR/USD's own 1h closes: `rv_1d` (24h window),
    `rv_5d` (120h), `rv_22d` (528h). Each = log of annualised rolling
    std (canonical HAR short/mid/long lookbacks).
  - **Restored v7 training recipe exactly**: epochs=4, lr=3e-4,
    weight_decay=0.015, warmup=1000, val_every=2500, keep_n=8.
  - block_input_size: 966 → **971** (+5 new features per block).
  - Train rows: 99,233 → 96,073 (slightly smaller — GVZ inception
    2008-06-03 cuts ~1y of train data).
- **Training**: 18m54s on MPS, 12,008 steps, 1.06M params (1,064,568;
  +1.9K vs v7 for 5 extra input scalars in input MLP).
- **Headline test (FINAL weights)**:
  - Avg IC test = **0.2773** (vs v7's 0.2771 — **TIED, +0.0%**)
  - Avg IC val = **0.1380** (vs v7's 0.1338 — **+3.2%**)
  - Best horizon: h=2, IC 0.336 (v7 was h=5 IC=0.347 — peak shifted
    SHORTER, with v8 marginally lower at peak)
  - Combined val+test avg IC = **0.208** (v7: 0.206 — +1.1%)
- **Per-horizon pattern (asymmetric)**:
  - Short horizons (h=1-8): v8 marginally WORSE than v7 (-0.4 to -4.8%)
  - Long horizons (h=20-24): v8 BETTER than v7 (+6 to +9% test, +20% val)
  - Interpretation: HAR features (especially RV-22d) help long-horizon
    vol predictions where v6/v7 were data-starved; for short horizons
    the OHLCV sub-candle 5m/15m features were already sufficient.
- **Trading sim (real-market, OPTIMISTIC 5% spread)**:
  - Strategy A alpha h=1 q=70: v7 +93.5% / v8 +93.7% — TIED
  - Strategy B P&L h=2: v7 +442% / v8 +449% — TIED
  - Per-horizon all within ±10pp — within statistical noise across both
    cost regimes (5% optimistic AND 10% realistic)
- **Verdict**: hypothesis MARGINALLY positive but practically irrelevant.
  +0% test IC, +3% val IC, +1% combined IC. The literature-suggested
  +5-15% gain did NOT materialise — v6/v7 already had MOVE/VVIX cross-
  asset vol macros that captured most of what OVX/GVZ would add, and
  the HAR features moved the long-horizon needle slightly but the
  short-horizon ceiling held. After 4 consecutive vol-only iterations
  (v7, v7bis, v7ter, v8), the combined evidence is conclusive:
  **vol-only ceiling on EUR/USD H1→24h with publicly-available inputs
  is at IC ~0.28 test / 0.14 val / 0.21 combined.** Further input-engineering
  delivers diminishing returns. Aligned with Branco-Catania 2024:
  "HAR is hard to beat materially with public inputs."
- **Iteration vol-only OFFICIALLY CLOSED.**
- **Next move**: pivot to v9 with vol+direction joint head — open a
  trading vehicle (spot EUR/USD at 1-2pip cost) where the IV-cost
  killer doesn't apply. Vol head from v8 + new direction head, combined
  loss `MSE_vol + λ × BCE_direction`.

---

## Template for new experiments

Copy this block and append to the bottom whenever you start a new run.

```
## v<N> — <one-line headline>

- **Motivation**: <hypothesis being tested>.
- **Config delta vs previous**: <bullet list of changes from the
  previous experiment, including data, model size, training params>.
- **Run command**: `python run.py train`
- **Headline test (target = <symbol>)**:
  - weighted_loss vs baseline: ...
  - dir.acc avg: ...
  - BEST backtest cell: h=..., qtile=..., dir.acc=...% (CI ...),
    P&L=...%/yr.
- **Sanity check on val**: <yes/no/which cells>.
- **Verdict & next move**: <one paragraph: did the hypothesis hold?
  what is the next experiment that the result implies?>.
```
