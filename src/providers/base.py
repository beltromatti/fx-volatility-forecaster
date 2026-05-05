"""Abstract Provider interface.

A Provider knows how to fetch a set of (symbol, timeframe) historical
OHLCV series and return them as plain pandas DataFrames with a
canonical schema. The orchestrator in src/data.py is provider-agnostic:
swap a Provider, get a different data source.

Canonical DataFrame schema returned by `fetch_ohlcv`:
    columns : ['timestamp', 'open', 'high', 'low', 'close', 'volume']
    dtypes  : timestamp -> int64 (UTC milliseconds, aligned to timeframe)
              o,h,l,c   -> float64
              volume    -> float64 (may be 0 for assets without volume)
    sorted ascending by timestamp, no duplicates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import pandas as pd


class ProviderError(RuntimeError):
    """Raised when a provider cannot satisfy a request."""


@dataclass(frozen=True)
class FetchSpec:
    """One concrete fetch request: which symbol, which timeframe, which range."""
    symbol: str
    timeframe: str        # one of "5m", "15m", "30m", "1h", "1d"
    start_ms: int
    end_ms: int           # exclusive


class Provider:
    """Abstract interface every data source implements."""

    name: str = "abstract"
    supported_timeframes: Sequence[str] = ()

    async def fetch_ohlcv(self, spec: FetchSpec) -> pd.DataFrame:
        """Fetch one (symbol, timeframe) series and return canonical DF."""
        raise NotImplementedError

    async def close(self) -> None:
        """Release any persistent resources (HTTP sessions, etc.)."""
        return None
