# Technical documentation

Technical reference for the FX Volatility Forecaster harness — the
stable abstractions, code organisation, and engineering contracts.
Everything here is **research-agnostic**: the same harness can train
any model variant on any provider's data without changing this layer.

For specific experiment results see [experiments.md](experiments.md).
For the literature this design draws from see [research/research.md](research/research.md).

---

## 1. Stack

| layer | choice | why |
|---|---|---|
| Language | Python 3.10+ (tested on 3.14) | broad ecosystem, easy provider plumbing |
| DL framework | PyTorch ≥ 2.2 | MPS support for Apple Silicon, mature distributed if scaled later |
| Tensor I/O | safetensors ≥ 0.4 | safer than `torch.save` (no pickle), small/fast |
| Dataframes | pandas ≥ 2.1 | wide-CSV pipeline, time-series ops |
| Numerics | numpy ≥ 1.26 | window normalisation, IC computations |
| Config | PyYAML ≥ 6.0 | human-editable single source of truth |
| Async I/O | aiohttp ≥ 3.9, tenacity ≥ 8.2 | parallel provider downloads, retry logic |
| FX data | histdatacom ≥ 0.78 + pytz | free no-login forex M1 source |
| Macro data | yfinance ≥ 0.2 | free no-login daily series |
| TUI | rich ≥ 13.7 | live training console, panels, sparklines |

No GPU library deps assumed; CUDA is auto-detected if present, otherwise
falls back to MPS (Apple Silicon) or CPU.

Hard rules:
- **No `tqdm`**. All progress UI is custom in `src/tui.py` (Unicode-block
  bars + `LiveScreen` context manager built on rich primitives).
- **safetensors only** for checkpoints — never `torch.save`.
- **No hardcoded fallbacks** when reading config: missing keys raise
  loudly at startup.

---

## 2. Repo layout

```
quantitative-finance-engine/
├── README.md                    # short, results-first; links here for tech detail
├── documentation.md             # this file
├── experiments.md               # scientific journal — one section per run
├── research/                    # academic references
│   ├── research.md              # what we took from each paper
│   └── *.pdf                    # open-access PDFs
├── config.yaml                  # single source of truth (every knob)
├── run.py                       # CLI: data | train | test | predict
├── requirements.txt
│
├── src/                         # library code
│   ├── __init__.py
│   ├── utils.py                 # config loader, SampleSpec, normalisation
│   ├── tui.py                   # custom Rich-based live UI primitives
│   ├── event_calendar.py        # FOMC + NFP dates → distance features
│   ├── tradeability.py          # baseline + stratified + backtest reports
│   ├── data.py                  # provider orchestration → wide CSVs
│   ├── dataset.py               # torch Dataset over wide CSV
│   ├── model.py                 # encoder + transformer + horizon head
│   ├── predict.py               # Predictor (single forward call site) + live
│   ├── test.py                  # evaluate(), report writer, sim integration
│   ├── train.py                 # training loop, TUI, checkpoints, final test
│   └── providers/
│       ├── base.py              # Provider abstract interface
│       ├── histdata.py          # forex M1 yearly bundles via histdatacom
│       ├── dukascopy.py         # forex M1 daily files (legacy)
│       └── yfinance_provider.py # macro daily closes
│
├── data/                        # all generated, all gitignored
│   ├── train/train.csv          # wide hourly CSV
│   ├── validation/validation.csv
│   ├── test/test.csv
│   └── _histdata_cache/         # persistent yearly forex bundles
│
├── model/                       # per-experiment subdirs (gitignored weights)
│   └── <experiment.name>/
│       ├── final.safetensors
│       └── checkpoints/
│           ├── step_NNNNNNNNN.safetensors
│           └── best.json
│
├── reports/                     # per-experiment subdirs (gitignored)
│   └── <experiment.name>/
│       ├── train_report.md
│       ├── train_metrics.json
│       ├── test_report.md
│       └── test_metrics.json
│
├── scripts/                     # one-off helpers (verifications, ablations)
│   ├── README.md                # inventory
│   ├── verify_v*.py             # data-pipeline sanity checks
│   ├── analyze_*.py             # per-symbol / per-split deep dives
│   └── simulate_v6_*.py         # trading simulators (naive + real-market)
│
└── logs/                        # rotating training logs (gitignored)
```

---

## 3. CLI surface — `run.py`

Every workflow goes through one entry point. Every command reads
parameters from `config.yaml`; only two CLI flags exist.

```
python run.py data                       # download + assemble wide CSVs
python run.py train                      # train + auto-final-test
python run.py test                       # re-evaluate model/<name>/final.safetensors
python run.py test  --model PATH         # evaluate any checkpoint
python run.py predict                    # live 24h forecast for default symbol
python run.py predict --symbol SYM       # live 24h forecast for SYM
```

The CLI is a thin dispatcher; all real work is in `src/{data,train,test,predict}.run_*`.

---

## 4. The data pipeline (`src/data.py`)

```
forex M1 per symbol  (parallel async via Provider)
        ↓ aggregate to {5m, 15m, 30m, 1h}
        ↓ require all timeframes present + 5m→1h aggregate-consistent
macro daily series   (parallel async via YFinanceProvider)
        ↓ forward-fill onto the hourly grid
event calendar       (FOMC + NFP, hardcoded + derived)
        ↓ compute hours_to_next / hours_since_last per event
HAR features         (computed per row from EUR/USD's own 1h closes)
        ↓ rolling std × √8760 → log → 3 columns (24h, 120h, 528h windows)

joint hourly DataFrame  (inner-join across all symbols, NaN-clean)
        ↓ split chronologically (test_months / val_months from edge)

data/{train,validation,test}/<split>.csv   (wide hourly CSV)
```

**Wide CSV column layout (deterministic, generated by `column_names()`):**

```
timestamp,
SYM1_5m_0_o, ..., SYM1_5m_11_v,         (12 candles × 5 features)
SYM1_15m_0_o, ..., SYM1_15m_3_v,        ( 4 candles × 5 features)
SYM1_30m_0_o, ..., SYM1_30m_1_v,        ( 2 candles × 5 features)
SYM1_1h_o, SYM1_1h_h, SYM1_1h_l, SYM1_1h_c, SYM1_1h_v,   ( 1 × 5)
SYM2_...                                (next symbol, same structure)
...
macro_<name1>, ..., macro_<nameM>       (one daily close per macro)
event_<ev1>_to_next_h, event_<ev1>_since_last_h, ...  (2 per event)
har_<name1>, ..., har_<nameH>           (one log-vol per HAR window)
```

For 10 forex symbols × 19 sub-candles × 5 features + 14 macro + 4 event +
3 HAR = **971 columns** + timestamp = wide row width.

**Splits are end-anchored**: `test_months` and `validation_months` are
counted backward from the most recent timestamp in the joint DataFrame.
This means val and test windows are stable across config changes that
only affect train (e.g. earlier `start_date`, different macro lists with
later inception).

---

## 5. The Provider abstraction (`src/providers/`)

Every external data source implements one interface:

```python
class Provider:
    async def fetch_ohlcv(self, spec: FetchSpec) -> pd.DataFrame: ...
```

Currently shipped:

| provider | data | login? | history | notes |
|---|---|---|---|---|
| `HistDataProvider` | Forex M1 yearly bundles | no | back to ~2000 | persistent on-disk cache, ~2 min for 10y/10pairs |
| `DukascopyProvider` | Forex M1 daily files | no | back to ~2003 | has volume but heavily throttled (~2h for 10y/10pairs) |
| `YFinanceProvider` | Macro / equities daily | no | broad | one DataFrame per ticker |

Adding a source: subclass `Provider`, register in
`data.py::build_forex_provider` or `build_macro_provider`, reference
the new name in `config.yaml`. No other file needs to change.

---

## 6. The model (`src/model.py`)

Three-stage architecture, all dimensions read from `config.yaml > model`:

```
FlatBlockEncoder       (n_blocks=168 hours, in parallel via shared MLP)
        ↓
TimeTransformer        (pre-norm GELU encoder + positional + calendar
                        + optional asset-id embeddings + optional query token)
        ↓
HorizonHead            (MLP, emits H=24 predictions per sample)
```

Block input width is `n_symbols * sum(cph) * features + n_macro + 2*n_events + n_har_features`,
all derived from config. Adding inputs is a config-only change.

**Two output modes** controlled by `model.output_head.target_type`:
- `"log_return"` — signed log(close_{H+h} / anchor_close), per horizon. Direction prediction.
- `"log_abs_return"` — log(|signed_log_return| + ε) per horizon. Vol prediction.

**Two forward modes** controlled by `model.asset_id.enabled`:
- `true` — multi-asset training, asset-id embedding + query token; shared
  model predicts any of N symbols.
- `false` — single-target mode, head reads the last block token directly.

**Normalisation (in `utils.normalise_window`)**:
- OHLC: log-ratio vs the symbol's last 1h close in the window.
- Volume: log1p centred against the median 1h volume in the window.
- Macro: log-ratio vs the macro's last value in the window.
- Event distances: divided by `max_hours` (clipped to [0, 1]).
- HAR features: delta from anchor block's value (already log-vol).

Normalisation is **scale-invariant** — works across forex's tight
ranges, equity's wider ones, and crypto's 3+ orders of magnitude.

---

## 7. The dataset (`src/dataset.py`)

`JointMarketDataset` produces one sample per `(anchor_row, target_symbol_idx)`
pair. Each sample is a dict:

```python
{
    "blocks_flat":      torch.float32 (n_blocks=168, block_input_size),
    "target":           torch.float32 (horizon=24,),
    "target_symbol_id": torch.long   (),
    "anchor_price":     torch.float32 (),
    "anchor_ts_ms":     int,
    "hour_of_day":      torch.long (n_blocks,),
    "day_of_week":      torch.long (n_blocks,),
}
```

**`single-target` mode** (config: `data.target_only_symbol: SYMBOL`)
restricts every anchor to one fixed target — `len(dataset) = n_anchors`.

**Mixed-asset mode** (target_only_symbol omitted) pairs every anchor with
every symbol — `len(dataset) = n_anchors * n_symbols`. Combined with
`shuffle=True` this yields cross-symbol mixed batches automatically.

Calendar embeddings are computed from each block's **real** UTC
timestamp (not from a contiguous-clock assumption), so forex weekend
gaps don't lie about the actual hour-of-day / day-of-week.

---

## 8. Training (`src/train.py`)

Per-step:
1. Pull a batch.
2. Forward through `Predictor` (the only call site of `model.forward(...)`).
3. Weighted MSE loss in target-units (max weight at h=1, decaying to a
   floor at h=24; weights from `utils.horizon_weights`).
4. AdamW with cosine LR + warmup, AMP on CUDA, gradient clipping.

Periodic (`validation_every_steps`):
- Checkpoint to `model/<name>/checkpoints/step_NNNNNNNNN.safetensors`.
- Evaluate on val split via `test.evaluate()` (no duplicated logic).
- Update `best.json` if val_loss is the new minimum.

End of training:
- LAST weights → `model/<name>/final.safetensors`.
- Auto-run `test.run_test()` on those last weights against the test split.
- Write `reports/<name>/train_report.md` + `train_metrics.json`.
- Loud warning if a mid-training checkpoint had lower val_loss than the
  final model — both files are kept.

**Triple-defence**: every save / test / report write is individually
wrapped in try/except, and the latest weights are rolling-saved at every
checkpoint. No single late-stage failure can vanify hours of training.

---

## 9. Evaluation + tradeability (`src/test.py` + `src/tradeability.py`)

`run_test()` walks the test split end-to-end and emits a markdown
report containing:

- aggregate metrics (weighted_loss, MAE, RMSE, MAPE, dir.acc).
- per-symbol breakdown.
- per-horizon breakdown (h=1..24).
- **tradeability section**, dispatched on `target_type`:

**Mode A — `log_return` (directional)**:
- Predict-zero baseline weighted MSE.
- Per-horizon dir.acc stratified by predicted magnitude (top 50/30/10/5%).
- Backtest cells across (horizon × magnitude_threshold) with edge after
  configurable round-trip cost, trades/yr (with horizon-overlap correction),
  estimated annual P&L, 95% CI on dir.acc.
- A "BEST cell" with statistical-significance verdict.

**Mode B — `log_abs_return` (vol)**:
- Predict-mean baseline weighted MSE.
- Per-horizon Spearman IC (information coefficient).
- Median-split classifier accuracy.
- Top-10% vol lift (realised vol on top-10%-pred / population mean).
- Per-horizon calibration deciles (mean predicted vs mean realised log-vol).
- A "BEST horizon" by IC.

The dispatcher logic is in `tradeability.build_report()`.

---

## 10. Live prediction (`src/predict.py`)

`run_live_predict()` uses the same forward contract as training:

1. Determine the latest closed 1h candle (`latest_closed_1h_start()`).
2. Download just enough recent history (last 7 days + safety margin)
   via the same providers as the data pipeline.
3. Cross-symbol intersect, macro forward-fill, event distance compute,
   HAR feature compute — same as the offline pipeline.
4. Per-symbol log-ratio normalise via the same `normalise_window()` call.
5. Forward through `Predictor.predict_log_returns()`.
6. Recover prices via `price = anchor_close * exp(model_output)` (or
   render log-vol per horizon if `target_type = log_abs_return`).
7. Append the prediction to `reports/<name>/predict_log.txt`.

Same forward, byte-identical preprocessing as training time.

---

## 11. Configuration philosophy

`config.yaml` is the **single source of truth**. Every knob — data
range, symbols, providers, model dimensions, training schedule, test
analysis parameters, paths, experiment name — lives there. Reading
from config never silently defaults; missing keys fail loudly via
`_Cfg.req()`.

**Per-experiment isolation**: set `experiment.name: <tag>` and every
artifact lands under `model/<tag>/` and `reports/<tag>/`. Path templates
in `training.paths`, `test.paths`, etc. use `{name}` substitution
resolved at load time by `utils.resolve_run_path()`.

---

## 12. Code contracts (the things that should never break)

- **One forward path**. `Predictor` in `src/predict.py` is the **only**
  place that calls `model.forward(...)`. `train.py`, `test.py`, and the
  live predict all go through it. Same forward, byte-identical
  preprocessing.
- **No duplicated logic**. `train.py` reuses `evaluate()` from
  `test.py` for validation and the final test. Window assembly +
  normalisation live exclusively in `src/utils.py`.
- **Custom TUI everywhere**. `tqdm` is forbidden. `src/tui.py` provides
  Unicode-block bars, sparklines, panels, and a `LiveScreen` context
  manager. No third-party progress library appears in the project.
- **Reproducible**. `training.seed` controls every RNG (PyTorch global,
  numpy, DataLoader generator).
- **Safetensors only** for every checkpoint and final weights — never
  `torch.save`.
- **Per-experiment subdirs**. Bumping `experiment.name` is the only
  step required to start a new run without overwriting the previous
  one's artifacts.

---

## 13. Workflow for a new experiment

```bash
# 1) edit config.yaml — bump experiment.name, change whatever's under test
vim config.yaml

# 2) (re-)build the wide CSVs if data inputs changed
python run.py data

# 3) train (also auto-runs final test on last weights)
python run.py train

# 4) re-evaluate any saved checkpoint with the same plumbing
python run.py test --model model/<name>/checkpoints/step_*.safetensors

# 5) live forecast for the configured target
python run.py predict
```

Then append a new section to `experiments.md` using the template at the
bottom of that file: motivation → config delta → headline numbers →
sanity-check on val → verdict & next move.

---

## 14. Caveats & non-goals

- This is a **research harness**, not a production trading system.
- The tradeability section is a **first-order check**, not a full
  backtest. No order-book modelling, no slippage, no risk management,
  no portfolio construction.
- Live prediction is **forecast only** — no broker integration, no
  order routing, no position management.
- All shipped data sources are free and require no account. Adding a
  paid source is a `Provider` subclass; the rest of the engine stays
  untouched.
- "BEST cell with positive estimated annual P&L" is necessary but
  **not sufficient** evidence of a tradeable edge. See the trading
  simulators in `scripts/simulate_v6_*.py` for the cost-honest
  follow-up analyses (with implied vol proxy and realistic options
  bid-ask).
