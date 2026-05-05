# scripts/

One-off helper scripts written during specific experiments. Not part of
the production codebase under `src/` — they import from it. Kept here so
every analysis we ran is reproducible from a `git checkout`.

Run them from the repo root, e.g.

```bash
.venv/bin/python scripts/verify_v5_extended.py
.venv/bin/python scripts/analyze_per_symbol.py model/v3_multi/checkpoints/best.safetensors EURUSD test
```

Some scripts hardcode the project path; that's intentional (these are
disposable diagnostic tools, not portable utilities). Edit them in place
if the repo moves.

## Inventory

### Verification scripts — sanity-check the output of `python run.py data`

| script | when written | what it checks |
|---|---|---|
| `verify_v2_crypto.py` | v2 (Apr 30) | Per-split crypto wide CSVs (timestamps, OHLCV, HLOC consistency, cross-tf 5m→1h, per-symbol close ranges). |
| `verify_v3_forex.py` | v3 (May 2) | Same as v2 + macro section + weekday distribution check (forex-aware). Outputs per-symbol predict-zero baselines. |
| `verify_v5_extended.py` | v5 (May 3) | Same as v3 + event-distance section. Adapted for the 965-column wide schema with 10 macro + 4 event columns. |

### Analysis scripts — post-hoc tradeability inspection

These scripts loop a saved model over the (test|val|train) split for a
chosen symbol, then compute per-horizon directional accuracy stratified
by predicted magnitude, calibration tables, and an estimated annual P&L
for each (horizon, threshold) cell. Used during the v3 → v4 → v5
debugging cycle to validate or refute claims of trading edge.

NOTE: from v5 onward, this analysis is **baked into `src/test.py`** via
`src/tradeability.py` and runs automatically as part of every
`python run.py test`. These standalone scripts remain useful for:
  - re-analysing OLD checkpoints saved before v5,
  - quickly comparing two checkpoints side-by-side,
  - filtering by an arbitrary symbol (test.py respects the configured
    target_only_symbol; these scripts override it).

| script | when written | what it does |
|---|---|---|
| `analyze_eurgbp_v3_initial.py` | v3 (May 3) | First ad-hoc EURGBP-specific analysis on the v3_multi best checkpoint. The script that produced the misleading "EURGBP shows 33% MSE reduction" headline before we cross-checked on val. Kept for reproducibility. |
| `analyze_per_symbol.py` | v3/v4 (May 3) | Generalised version, takes `<ckpt> <symbol> [split]` and auto-detects whether the checkpoint has the asset_id embedding (v3 yes, v4/v5 no). The most reusable one — used to demolish the EURUSD test-set "edge" by cross-checking val. |
| `analyze_all_splits.py` | v4 (May 3) | Runs `analyze_per_symbol.py`-style inference on all three splits (train + val + test) and aggregates into a single 10-year view. The script that confirmed v3_multi has zero generalisable directional edge on EURUSD. |

## When to write a new one

If you're about to do an ad-hoc analysis for a one-off question, write
the script HERE rather than in `/tmp`. Once it survives that one
session it counts as something you'll want to re-run later, and it's
documentation for your future self.
