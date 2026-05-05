"""FX Volatility Forecaster - source package.

Submodules
----------
utils    : config loader, normalization, window assembly, misc helpers.
tui      : custom Rich-based TUI primitives (no preset progress bars).
data     : parallel Binance download pipeline + split into CSVs.
dataset  : torch Dataset + collation, shared by train and test.
model    : per-block encoder + transformer, ~50M parameters.
predict  : Predictor (single forward path) and live standalone inference.
test     : evaluation loop and report writer (used by train.py too).
train    : training loop with live TUI, checkpointing, final test+report.
"""
