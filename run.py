#!/usr/bin/env python3
"""
FX Volatility Forecaster - top-level dispatcher.

Usage:
    python run.py data                       # download N symbols + write wide CSVs
    python run.py train                      # train the model (also runs final test)
    python run.py test                       # evaluate model/final.safetensors on test set
    python run.py test --model PATH          # evaluate any checkpoint instead of final
    python run.py predict                    # live 24h forecast for predict.default_target_symbol
    python run.py predict --symbol ETHUSDT   # live 24h forecast for a specific symbol

Every command reads its parameters from ./config.yaml. Optional flags:
  --symbol  (predict only) target symbol; must be in data.symbols.
  --model   (test only)    path to a .safetensors checkpoint; defaults to
                           training.paths.final_model_path.
"""

from __future__ import annotations

import argparse
import sys
import traceback

from src import tui


COMMANDS = ("data", "train", "test", "predict")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run.py",
        description="Top-level entry point for the FX Volatility Forecaster.",
    )
    p.add_argument("command", choices=COMMANDS,
                   help="Which stage of the pipeline to run.")
    p.add_argument("--symbol", default=None,
                   help="(predict only) target symbol; must be in data.symbols. "
                        "Defaults to predict.default_target_symbol.")
    p.add_argument("--model", default=None,
                   help="(test only) path to a .safetensors checkpoint. "
                        "Defaults to training.paths.final_model_path.")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    cmd = args.command

    tui.section(f"FX VOLATILITY FORECASTER  ·  {cmd.upper()}")

    try:
        if cmd == "data":
            from src.data import run_pipeline
            run_pipeline()
        elif cmd == "train":
            from src.train import run_training
            run_training()
        elif cmd == "test":
            from src.test import run_test
            from pathlib import Path as _Path
            run_test(model_path=_Path(args.model) if args.model else None)
        elif cmd == "predict":
            from src.predict import run_live_predict
            run_live_predict(target_symbol=args.symbol)
        else:
            tui.err(f"unknown command: {cmd}")
            return 2
    except KeyboardInterrupt:
        tui.warn("interrupted by user (Ctrl-C)")
        return 130
    except Exception as e:
        tui.err(f"{type(e).__name__}: {e}")
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
