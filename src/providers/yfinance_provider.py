"""yfinance macro provider.

Free, no-login source for macro time series (DXY, gold, oil, VIX,
S&P 500 futures, US 10Y yield, etc.) at daily granularity. Hourly is
limited to ~730 days by Yahoo, so we fetch daily for the full 10y
range and forward-fill onto the hourly grid in src/data.py.

Default tickers (Yahoo notation):
    DX-Y.NYB   ICE U.S. Dollar Index
    GC=F       Gold futures (continuous)
    CL=F       Crude oil futures (continuous)
    ^VIX       CBOE Volatility Index
    ES=F       S&P 500 E-mini futures (continuous)
    ^TNX       US 10-year Treasury yield (×10)
"""

from __future__ import annotations

import asyncio
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .base import FetchSpec, Provider, ProviderError


warnings.filterwarnings("ignore", message=".*auto_adjust.*")
warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")


class YFinanceProvider(Provider):
    """Macro daily OHLCV via yfinance."""

    name = "yfinance"
    supported_timeframes = ("1d",)

    def __init__(self, max_concurrent: int = 4):
        self.max_concurrent = max_concurrent
        self._pool = ThreadPoolExecutor(max_workers=max_concurrent)

    async def close(self) -> None:
        self._pool.shutdown(wait=False)

    @staticmethod
    def _to_canonical(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(
                columns=["timestamp", "open", "high", "low", "close", "volume"]
            )
        # yfinance returns a tz-aware DatetimeIndex (often US/Eastern)
        # Normalise to UTC ms aligned to start-of-day.
        df = df.copy()
        if df.index.tzinfo is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")
        # daily index -> 00:00 UTC, in milliseconds.
        # Use per-element .timestamp() because pandas .asi8 unit varies
        # across tz-aware vs naive DatetimeIndex on different pandas
        # versions; this loop is robust and tiny (a few thousand entries).
        norm = df.index.normalize()
        if norm.tz is not None:
            norm = norm.tz_convert("UTC")
        norm_ms = np.array(
            [int(round(t.timestamp() * 1000)) for t in norm],
            dtype=np.int64,
        )
        out = pd.DataFrame({
            "timestamp": norm_ms,
            "open":   df["Open"].astype(np.float64).to_numpy(),
            "high":   df["High"].astype(np.float64).to_numpy(),
            "low":    df["Low"].astype(np.float64).to_numpy(),
            "close":  df["Close"].astype(np.float64).to_numpy(),
            "volume": df["Volume"].astype(np.float64).to_numpy() if "Volume" in df else 0.0,
        })
        out.dropna(subset=["close"], inplace=True)
        out.sort_values("timestamp", inplace=True, kind="mergesort")
        out.drop_duplicates(subset=["timestamp"], keep="last", inplace=True)
        out.reset_index(drop=True, inplace=True)
        return out

    def _blocking_fetch(self, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        import yfinance as yf
        start_dt = datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc)
        end_dt = datetime.fromtimestamp(end_ms / 1000, tz=timezone.utc)
        try:
            df = yf.Ticker(symbol).history(
                start=start_dt.date(),
                end=end_dt.date(),
                interval="1d",
                auto_adjust=False,
                actions=False,
                raise_errors=False,
            )
        except Exception as e:
            raise ProviderError(f"yfinance failed for {symbol}: {e}") from e
        return self._to_canonical(df)

    async def fetch_ohlcv(self, spec: FetchSpec) -> pd.DataFrame:
        if spec.timeframe != "1d":
            raise ProviderError(
                f"YFinanceProvider only supports daily granularity, got {spec.timeframe!r}"
            )
        loop = asyncio.get_event_loop()
        df = await loop.run_in_executor(
            self._pool, self._blocking_fetch, spec.symbol, spec.start_ms, spec.end_ms,
        )
        if df.empty:
            raise ProviderError(f"yfinance returned no rows for {spec.symbol}")
        return df
