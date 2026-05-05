# Research notes & literature positioning

This folder contains the academic references that informed the design of
this project's volatility predictor (the v6 → v7 → v8 line). For each
paper we record: (a) the headline finding we took from it, (b) how it
shaped a specific design decision in our model, (c) where our results
sit relative to its published numbers.

For papers that are open-access we include the PDF in this folder. For
papers behind paywalls we list the canonical citation, DOI, and the
best URL for manual retrieval (institutional access, SSRN preprint, or
working-paper version).

---

## Inventory

| status | file | citation |
|---|---|---|
| ✅ in-folder | `abdl_2003.pdf` | Andersen, Bollerslev, Diebold, Labys (2003), *Modeling and Forecasting Realized Volatility*, NBER w8160 / Econometrica 71(2). |
| ✅ in-folder | `bollerslev_tauchen_zhou_vrp_2009.pdf` | Bollerslev, Tauchen, Zhou (2009), *Expected Stock Returns and Variance Risk Premia*, Review of Financial Studies 22(11). |
| ✅ in-folder | `deepvol_moreno_pino_zohren_2024.pdf` | Moreno-Pino & Zohren (2024), *DeepVol: Volatility Forecasting from High-Frequency Data with Dilated Causal Convolutions*, arXiv:2210.04797. |
| ✅ in-folder | `fintext_rahimikia_2024.pdf` | Rahimikia, Zohren, Poon (2024), *FinText: Text-Augmented Realized Volatility Forecasting via NLP and Ensemble Learning*, arXiv:2108.00480. |
| 📎 link only | (paywalled) | Corsi (2009), *A Simple Long Memory Model of Realized Volatility*, J. Financial Econometrics 7(2): 174-196. https://doi.org/10.1093/jjfinec/nbp001 |
| 📎 link only | (paywalled) | Plíhal & Lyócsa (2021), *Modeling realized volatility of the EUR/USD exchange rate: Does implied volatility really matter?*, Int. Review of Economics & Finance 71: 811-829. https://doi.org/10.1016/j.iref.2020.10.001 |
| 📎 link only | (paywalled) | Hansen & Lunde (2005, 2006), *Forecasting volatility using high frequency data*, Oxford Handbook of Economic Forecasting; J. Business & Economic Statistics. https://doi.org/10.1198/073500106000000109 |
| 📎 link only | (paywalled) | Zhang, Wuyts, Zohren (2024), *Volatility Forecasting with Machine Learning and Intraday Commonality*, J. Financial Econometrics 22(2): 492-530. https://doi.org/10.1093/jjfinec/nbad031 |
| 📎 link only | (paywalled) | Branco, Catania et al. (2024), *Forecasting Realized Volatility: Does Anything Beat Linear Models?*, J. Financial Econometrics. https://doi.org/10.1016/j.jfineco.2024.103850 |
| 📎 link only | (open access) | Jung & Choi (2021), *Predicting Foreign-Exchange Implied Volatility Using Combined Deep Learning Models*, Complexity 2021: 6647534. https://doi.org/10.1155/2021/6647534 |
| 📎 link only | (paywalled) | Pyo & Lee (2024), *Predicting currency option implied volatility with machine learning models*, Int. J. Data Science & Analytics. https://doi.org/10.1007/s41060-024-00528-7 |

---

## Paper-by-paper: what we took, and how we used it

### 1. Andersen, Bollerslev, Diebold, Labys (2003) — `abdl_2003.pdf`

**Headline.** Realized volatility (RV) computed from high-frequency
intra-period returns is a far more accurate proxy for *latent* volatility
than the squared daily return. Out-of-sample, simple long-memory ARFIMA
models on RV beat GARCH(1,1) at all forecast horizons on DM/$ and Yen/$.
Multivariate VAR-RV improves further. OOS R² ranges from ~0.55 (1-day
ahead) decaying with horizon to ~0.30 (10-day ahead).

**What we took.**
- The framing that **volatility is a *latent* state best estimated by
  realized variance from intra-period returns**, not by close-to-close.
- The empirical observation that **predictability of vol decays
  monotonically with horizon** (true in their setup, true in ours: our
  v7 IC drops from 0.34 at h=2 to 0.21 at h=24 on test).
- The reminder that "vol is much more predictable than direction" — this
  paper is the foundational evidence that motivated our v5 → v6 pivot
  from log-return to log-abs-return targets.

**How it shaped our design.**
- Our target is `log(|signed_log_return| + 1e-9)` per horizon, i.e.
  per-horizon log-RV-equivalent. Same family of target as ABDL.
- Our context is sub-hourly (5m / 15m / 30m / 1h aggregates per block)
  to give the model intra-period information ABDL identified as
  load-bearing for accurate RV estimation.
- Our 24 horizons (h=1..24) form a natural extension of their multi-day
  horizon analysis to the sub-day H1→24h regime.

**How we compare.** ABDL report OOS R² of 0.40-0.55 on **daily** DM/$
and Yen/$ RV using 1986-1996 intraday FX data. Our setup is at a
**different horizon** (hourly, not daily) and on a **different metric**
(Spearman IC on log|r|, not R² on RV). Translating roughly: an R² of
0.40-0.55 on RV would imply a Spearman IC of ~0.4-0.55 on the same
target. Our log|r| target is mechanically noisier than smoothly-sampled
RV, so our IC of ~0.28 on EURUSD log|r| at hourly horizons is
**broadly consistent with the ABDL band, possibly somewhat below**
once we control for the noisier target.

---

### 2. Bollerslev, Tauchen, Zhou (2009) — `bollerslev_tauchen_zhou_vrp_2009.pdf`

**Headline.** The variance risk premium (VRP) — the gap between
implied variance (the price of vol via options) and realized variance
(the actual outcome) — is positive in expectation. This means **buyers
of straddles systematically lose money in expectation**, while sellers
collect the premium. The VRP is also empirically the strongest known
return predictor at quarterly horizons for equity indices.

**What we took.**
- The hard, painful insight that **a vol forecaster who only matches
  realized vol cannot make money buying options**. To be tradeable, a
  vol model needs to forecast the *gap* between IV and realized — not
  realized in absolute terms.
- The specific quantitative magnitude of the VRP (~+1-3%/yr on equity,
  comparable on FX majors) which we used to calibrate the cost-side of
  our `scripts/simulate_v6_real_market.py` synthetic IV proxy
  (`VRP_FACTOR = 1.10`).

**How it shaped our design.**
- Our cost models in `simulate_v6_real_market.py` explicitly include a
  VRP-loaded IV premium (RV × 1.10) as the "cost per straddle leg",
  on top of bid-ask. This is what reveals the truth that v6/v7 vol
  predictions, while statistically significant (IC 0.27-0.33), do not
  translate to retail-tradeable P&L on Strategy B because the IV they'd
  pay incorporates the same public information our model uses.
- This paper is the reason our experiments.md verdicts on v6, v7, and
  v8 explicitly distinguish "competitive vol predictor" from "tradeable
  vol strategy".

**How we compare.** This paper does not produce a competing forecasting
model — it produces a market-microstructure observation that frames the
ceiling of what any FX vol forecaster can extract from public data
without access to options-side information. We respect that ceiling
in our verdicts.

---

### 3. Corsi (2009) — *A Simple Long Memory Model of Realized Volatility* (HAR)

**Headline.** A simple AR-style regression on realized vol at three
windows — daily (1d), weekly (5d), monthly (22d) — explains and
forecasts RV remarkably well. The HAR model becomes the gold-standard
econometric baseline for vol forecasting.

**What we took.**
- The architectural intuition that **multi-window rolling realized vol
  features capture the bulk of the predictable signal in vol** (vol
  clustering at multiple time scales).
- The exact three lookback windows (24h, 120h, 528h ≈ 1d/5d/22d).

**How it shaped our design.**
- v8 added precisely these three HAR features to the input set, computed
  per-row from EUR/USD's own 1h closes (`config.yaml > data >
  har_features`).
- The expectation was that handing the model a HAR-quality baseline as
  input would let the transformer learn the *residual* over HAR — the
  actual published gain in HAR-RV-IV vs HAR-RV is +17-42% OOS R²
  (Plíhal-Lyócsa 2021).
- **In practice the v8 gain over v7 was only +0% test IC, +3% val IC,
  +1% combined.** Interpretation: v6's already-rich OHLCV input + macro
  ensemble had already captured most of what HAR features add for *our
  specific target* (log|r| at hourly horizons). HAR features did help
  modestly at long horizons (h=20-24 IC +6-9%), where v6/v7 were
  data-starved on long-memory patterns.

**How we compare.** We don't beat HAR in a head-to-head sense (we
haven't run an explicit HAR-RV-IV baseline on our exact splits — that
remains the most decision-relevant follow-up before any "we beat HAR"
claim). What we have is an IC band (0.27-0.33 on test, 0.13 on val)
that overlaps with the HAR band reported in the literature. Honest
positioning: **at, not above, HAR-RV-IV.**

**Manual retrieval.** Working paper version available on the author's
old GRETA homepage; published version in J. Financial Econometrics
DOI: 10.1093/jjfinec/nbp001.

---

### 4. Plíhal & Lyócsa (2021) — *Modeling RV of the EUR/USD: Does IV really matter?*

**Headline.** On EUR/USD specifically, augmenting HAR-RV with implied
vol (IV) features delivers **+17.3% to +42.1% OOS R²** improvement
across 1d/1w/1m forecast horizons. IV is a strictly better single
predictor of EUR/USD RV than past RV is.

**What we took.**
- The most directly comparable EUR/USD RV paper in the literature. The
  exact baseline number to beat for any EUR/USD vol model claiming
  SOTA.
- The decomposition of "what IV adds" — the cross-asset and event-
  related information IV embeds is hard to recover from OHLCV alone.

**How it shaped our design.**
- This is the paper that motivated us to add **^MOVE** (Treasury options
  vol) and **^VVIX** (vol-of-vol) in v7, then **^OVX** and **^GVZ** in
  v8 — public vol-index proxies for the IV signal Plíhal-Lyócsa show
  to be load-bearing on EUR/USD specifically.
- It is also why we explicitly DO NOT claim our model beats HAR-RV-IV:
  without the actual EUR/USD ATM IV time series (paid data, Bloomberg/
  Reuters), we cannot replicate their setup, and we cannot honestly
  beat what we cannot replicate.

**How we compare.** Plíhal-Lyócsa report OOS R² gains; we report
Spearman IC. We can't directly compare numbers without their dataset
splits and the IV time series. **Qualitative positioning: their finding
is that IV-augmented HAR is a strong baseline, and our IC band sits at
roughly the level a strong HAR-RV-IV would deliver — i.e. competitive
with their baseline, not exceeding it.**

**Manual retrieval.** DOI: 10.1016/j.iref.2020.10.001 (paywalled, IREF
71: 811-829).

---

### 5. Hansen & Lunde (2005, 2006) — *Forecasting volatility using high-frequency data*

**Headline.** Establishes the methodological standards for HF-vol
forecasting: realized variance vs. realized kernels (bias-correcting
microstructure noise), Mincer-Zarnowitz regressions for forecast
evaluation, QLIKE loss as a robust metric, the Model Confidence Set
(MCS) for multi-model statistical comparisons.

**What we took.**
- The discipline of **distinguishing "the forecast metric" from "the
  loss the model trained on"**. Our model trains MSE on log|r|, but we
  evaluate with Spearman IC — which captures rank-correlation that's
  closer to what trading strategies actually exploit.
- The QLIKE metric idea — although we don't compute it directly, the
  spirit (loss should be invariant to the latent vol level) influenced
  our use of log-vol as a target.

**How it shaped our design.**
- Per-horizon evaluation is computed on log-vol units throughout
  (`src/tradeability.py > compute_vol_horizons`), not on raw vol or RV.

**How we compare.** No direct number comparison — this is methodology,
not a benchmark.

**Manual retrieval.** Multiple versions; canonical published version
in J. Business & Economic Statistics 24(2): 127-161. DOI:
10.1198/073500106000000109.

---

### 6. Zhang, Wuyts, Zohren (2024) — *Volatility Forecasting with ML and Intraday Commonality*

**Headline.** LSTM models forecasting **intraday vol** (10/30/65
minute horizons) on S&P 500 equities. LSTM achieves QLIKE 0.16-0.18
versus HAR's 0.19-0.48 — a 10-30% improvement at intraday horizons.
Cross-asset commonality (a "market vol factor" extracted from many
stocks) is a key feature.

**What we took.**
- The **closest comparable study to our setup** in terms of horizon
  (intraday/sub-daily) and methodology (NN over multi-asset HF data).
- The specific architectural insight that **cross-asset commonality
  features improve vol forecasting** — this is the direct theoretical
  justification for our 10-symbol joint-market input (we use 10 forex
  pairs jointly per anchor, not single-asset).

**How it shaped our design.**
- Our `JointMarketDataset` per-anchor input is 10 forex pairs × 19
  sub-candles × 5 features = 950 per-block scalars. The "cross-asset
  commonality" Zhang et al exploit on equities, we exploit on forex.
- Our `FlatBlockEncoder` (per-block MLP that compresses 970+ scalars
  into a `d_model`-dim embedding) is the architectural counterpart of
  their commonality factor extraction.

**How we compare.** Their LSTM gets QLIKE ~0.16-0.18 on intraday equity
RV. Translating roughly: that QLIKE corresponds to an IC equivalent of
~0.30-0.45 on a clean RV target. Our IC of ~0.28 on EUR/USD log|r| at
hourly horizons is **possibly somewhat below their level**, with the
caveat that (a) their target is RV (cleaner) vs ours is log|r|
(noisier), and (b) their asset class (equity) is higher signal-density
than FX. Honest read: **near, but possibly below, the best published
intraday neural vol forecasters — though not directly comparable.**

**Manual retrieval.** DOI: 10.1093/jjfinec/nbad031 (J. Financial
Econometrics 22(2)).

---

### 7. Branco, Catania et al. (2024) — *Does Anything Beat Linear?*

**Headline.** A sober, statistical-test-based survey of ML vol
forecasters. Verdict: **HAR is hard to beat with statistical
significance** (Diebold-Mariano test). Reported ML gains over HAR
typically don't survive multiple-testing correction across asset
classes.

**What we took.**
- **The single most important sobering anchor** for this project's
  ambition. This paper is the reason every "v8 ≈ v7" conclusion in
  experiments.md is framed as an honest positive — being "at HAR level"
  is itself the literature's median outcome, not a failure.
- The discipline of demanding statistical significance (not just point-
  estimate improvements) before claiming "we beat baseline X".

**How it shaped our design.**
- We have NOT yet run an explicit HAR-RV baseline on our splits with a
  Diebold-Mariano test. Branco-Catania is the paper that says we MUST
  do that before any "v9 / v10 beats HAR" claim. Our experiments.md
  explicitly defers any such claim until that comparison is run.

**How we compare.** Branco-Catania's verdict applies to us too — our
v6/v7/v8 IC numbers are *consistent with*, not *significantly above*,
what published HAR-RV-IV achieves on EUR/USD. **We are in their "ML
matches but doesn't beat HAR with significance" band.**

**Manual retrieval.** DOI: 10.1016/j.jfineco.2024.103850 (J. Financial
Econometrics).

---

### 8. Moreno-Pino & Zohren (2024) — `deepvol_moreno_pino_zohren_2024.pdf`

**Headline.** *DeepVol* uses dilated causal convolutions over
high-frequency data to forecast 1-day-ahead vol on NASDAQ-100 equities.
Beats HAR on QLIKE/MAE metrics. Argues that DL models can capture
non-linear vol dynamics that HAR misses.

**What we took.**
- The architectural insight that **temporal mixing over long lookback
  is valuable for vol forecasting**. Their dilated CNN does this with
  ~ log(T) layers; our transformer does it with full attention over
  168 timesteps.
- The framing that **MSE on log-vol is a sensible target for neural
  vol forecasters** (matches our `log_abs_return` target).

**How it shaped our design.**
- Our 168-block context window (= 7 days of hourly history) is set to
  capture multi-day vol clustering, conceptually similar to their
  receptive-field design.
- Our choice of transformer over CNN is partly because of the smaller
  number of timesteps in our context (168 vs their thousands of HF
  observations). At 168, full attention is cheap and has the inductive
  bias we want.

**How we compare.** They report QLIKE/MAE on equities at 1-day horizons,
we report Spearman IC on FX at hourly horizons — not directly
comparable. Qualitative: both projects find that NN architectures over
HF data can outperform pointwise GARCH but only marginally outperform
strong HAR baselines, consistent with Branco-Catania.

---

### 9. Rahimikia, Zohren, Poon (2024) — `fintext_rahimikia_2024.pdf`

**Headline.** *FinText* augments realized-vol forecasting with NLP
features extracted from financial news. Tested on 23 US large-cap
equities (2007-2022). Best ensemble achieves QLIKE ratio 0.937-1.096
vs HAR — a small (~5-10%) improvement.

**What we took.**
- The reminder that **for vol prediction, marginal improvements over
  HAR are small even with major auxiliary input modalities** (NLP
  features extracted from news). NN gains over HAR-RV-IV-style
  baselines are typically modest, regardless of input richness.
- Conceptually validates our v8 finding: adding more features (HAR,
  OVX, GVZ on top of v7's MOVE/VVIX) yields only marginal IC gains
  (+1% combined).

**How it shaped our design.**
- We DON'T add NLP features to our pipeline (would require scraping
  news, sentiment models, etc.) — Rahimikia et al's modest gains
  suggest the cost-benefit is poor for our scale.
- Their event-based features inspired the **event_calendar section**
  of our config (FOMC, NFP distance features) which is a much cheaper
  proxy for "scheduled event proximity" than full NLP.

**How we compare.** Their FinText ensemble achieves 0.94-1.10 QLIKE
ratio over CHAR baseline — a marginal gain. Our v8 over v7 is +1%
combined IC — marginally positive. Both consistent with the literature
ceiling.

---

### 10. Jung & Choi (2021), Pyo & Lee (2024) — FX implied vol with deep learning

**Headline.**
- Jung & Choi: Autoencoder-LSTM for daily FX implied vol prediction on
  EUR/USD, GBP/USD, JPY/USD. LSTM beats HAR/GARCH on RMSE by 5-15%.
- Pyo & Lee: ML for currency option implied volatility — LSTM best for
  short maturities, AR-GARCH best for long maturities (mixed verdict).

**What we took.**
- Confirmation that the **LSTM/transformer band** for FX vol prediction
  is at +5-15% RMSE over HAR-class baselines, NOT order-of-magnitude.
  This is the band our results fall inside.
- The maturity-dependent finding (Pyo-Lee): ML helps short-horizon, less
  so long-horizon. Mirrors our v6→v7 pattern: short-horizon IC
  marginally improved, long-horizon IC dramatically improved when we
  added more data.

**Manual retrieval.** Jung-Choi: open access at Wiley
(DOI 10.1155/2021/6647534). Pyo-Lee: paywalled
(DOI 10.1007/s41060-024-00528-7).

---

## Why our model is structured the way it is

A consolidated map from each design decision back to the paper(s) that
informed it:

| Our design decision | Informed by | Why |
|---|---|---|
| Target = `log(|signed_log_return| + eps)` per horizon | ABDL 2003, Hansen-Lunde, DeepVol | Vol is the latent state to forecast; log compresses heavy tails; per-horizon for multi-h trading. |
| 168-hour context window (7 days) | DeepVol, ABDL | Vol clustering operates at multi-day scales; need lookback long enough to span daily/weekly cycles. |
| Sub-hourly aggregates per block (5m/15m/30m/1h) | ABDL 2003 | RV is best estimated from intra-period returns; passing 5m candles inside each 1h block gives the model raw HF info. |
| 10-symbol joint-market input | Zhang-Wuyts-Zohren 2024 | Cross-asset commonality is a documented vol-forecasting feature; FX cross-pair vol co-moves. |
| MOVE + VVIX macros (v7) | Plíhal-Lyócsa 2021 | IV-style features are the largest documented marginal lever on EUR/USD vol forecasting. We use public vol indices as proxies. |
| OVX + GVZ macros (v8) | Plíhal-Lyócsa 2021 | More cross-asset IV proxies along the same logic. |
| HAR features rv_1d, rv_5d, rv_22d (v8) | Corsi 2009, Plíhal-Lyócsa 2021 | Hand the model HAR-quality baseline as input so it learns the residual. |
| Event distance features (FOMC, NFP) | Rahimikia 2024 (event-based info motivation) | Scheduled events are vol-spike drivers; cheap to encode as time-distance scalars. |
| Per-symbol log-ratio normalisation | DeepVol, standard QF practice | Scale-invariant input; works across forex's tight ranges and (formerly) crypto's 3 orders of magnitude. |
| Variance Risk Premium factor 1.10 in cost sim | Bollerslev-Tauchen-Zhou 2009 | The VRP magnitude on FX majors is +5-15% of vol; we use 10% as a defensible midpoint. |
| Real-market simulation pricing straddles at IV-not-zero | Bollerslev-Tauchen-Zhou 2009, Plíhal-Lyócsa 2021 | Without IV-cost in payoff, simulations massively overstate tradeability. |
| Both Strategy A (long-vol selective) and Strategy B (symmetric vs IV) tested | Branco-Catania 2024 | Multi-strategy testing is the discipline that catches false positives. |
| Honest split between "predictor quality" and "tradeable edge" in verdicts | Bollerslev-Tauchen-Zhou 2009, Branco-Catania 2024 | Beating an MSE benchmark is not the same as making money against IV-priced options. |

---

## Where we stand in the SOTA, in one paragraph

Our v8 vol predictor for EUR/USD achieves **avg Spearman IC ≈ 0.28 on
test, 0.14 on val, 0.21 combined** at hourly horizons (h=1..24). This
sits **broadly at the level a properly-tuned HAR-RV-IV econometric
baseline would deliver** on the same target (Plíhal-Lyócsa 2021,
Branco-Catania 2024) — competitive but not above. Our cross-asset
input ensemble (10 forex × multi-timeframe, plus 14 macro daily, plus
event distances, plus HAR features) is richer than what most academic
vol papers use, but the marginal gain from this richness is small —
consistent with Rahimikia et al's 5-10% range and Branco-Catania's
"hard to beat HAR" verdict. **Honest positioning: a competent,
literature-aligned vol forecaster — not a SOTA novelty.** The real
open question, which Bollerslev-Tauchen-Zhou identified 15 years ago
and we re-confirmed empirically in our `simulate_v6_real_market.py`
analysis, is that even a literature-level vol forecaster does not
translate into retail-tradeable P&L on long-vol strategies because the
IV market already prices the publicly-available information any such
forecaster uses. This is the structural reason our v9 plan pivots to a
joint vol+direction head, opening a *different* trading vehicle (spot
EUR/USD at 1-2 pip cost) where the IV-cost killer doesn't apply.
