"""Dukascopy forex provider.

Free, no-login source of historical forex OHLCV. Pulls per-day M1
(1-minute) candle archives in `bi5` format from the public datafeed:

    https://datafeed.dukascopy.com/datafeed/{INST}/{YYYY}/{MM-1:02}/{DD:02}/BID_candles_min_1.bi5

File layout (verified empirically):
    LZMA-compressed binary, 24 bytes per minute (1440 records / day).
    Per-record big-endian: uint32 sec_offset, int32 O, int32 C, int32 L,
                           int32 H, float32 volume.
    Field order is O,C,L,H (a Dukascopy quirk). Prices are point-values:
    multiply by 1e-5 for non-JPY pairs and 1e-3 for JPY pairs.

We download M1 in parallel and aggregate locally to whatever timeframes
the orchestrator asks for (5m/15m/30m/1h). Weekends and holidays return
all-zero candles which we drop on aggregation.

Forex symbols use Dukascopy's instrument naming: "EURUSD", "USDJPY",
"GBPUSD", etc. (no slashes, no suffixes).
"""

from __future__ import annotations

import asyncio
import lzma
import struct
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import aiohttp
import numpy as np
import pandas as pd

from .base import FetchSpec, Provider, ProviderError


# =============================================================================
# Constants
# =============================================================================

_BASE_URL = "https://datafeed.dukascopy.com/datafeed"
_RECORD_FMT = ">I4if"        # uint32 sec_offset + 4 int32 OCLH + float32 volume
_RECORD_SIZE = 24
_MINUTES_PER_DAY = 1440
_TF_MINUTES: Dict[str, int] = {"5m": 5, "15m": 15, "30m": 30, "1h": 60}
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; QFE-Dukascopy/1.0)"}


def _pip_multiplier(symbol: str) -> float:
    """1e-3 for JPY-quoted pairs (3-decimal precision), 1e-5 otherwise."""
    return 1e-3 if symbol.endswith("JPY") else 1e-5


# =============================================================================
# Rate limiter (sliding window)
# =============================================================================

class _RateLimiter:
    def __init__(self, max_per_minute: int):
        self.max_per_minute = max_per_minute
        self._timestamps: deque = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            import time
            now = time.monotonic()
            cutoff = now - 60.0
            while self._timestamps and self._timestamps[0] < cutoff:
                self._timestamps.popleft()
            if len(self._timestamps) >= self.max_per_minute:
                wait = 60.0 - (now - self._timestamps[0]) + 0.01
                await asyncio.sleep(wait)
                now2 = time.monotonic()
                cutoff2 = now2 - 60.0
                while self._timestamps and self._timestamps[0] < cutoff2:
                    self._timestamps.popleft()
            self._timestamps.append(time.monotonic())


# =============================================================================
# Provider
# =============================================================================

@dataclass
class _DayProgress:
    """Per-symbol mutable progress reported to the orchestrator."""
    symbol: str
    days_total: int = 0
    days_done: int = 0
    bytes_downloaded: int = 0
    candles_collected: int = 0
    status: str = "queued"
    error: Optional[str] = None


class DukascopyProvider(Provider):
    """Forex OHLCV via Dukascopy public datafeed."""

    name = "dukascopy"
    supported_timeframes = ("5m", "15m", "30m", "1h")

    def __init__(
        self,
        max_concurrent: int = 16,
        timeout_s: int = 30,
        retries: int = 5,
        backoff_base: float = 1.5,
        rate_limit_per_minute: int = 1200,
    ):
        self.max_concurrent = max_concurrent
        self.timeout_s = timeout_s
        self.retries = retries
        self.backoff_base = backoff_base
        self._sem = asyncio.Semaphore(max_concurrent)
        self._rate = _RateLimiter(rate_limit_per_minute)
        self._session: Optional[aiohttp.ClientSession] = None

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(limit=self.max_concurrent * 2, ssl=False)
            self._session = aiohttp.ClientSession(
                connector=connector, headers=_HEADERS,
            )
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None

    # --- single-day download + decode -------------------------------------

    @staticmethod
    def _build_url(symbol: str, day: datetime) -> str:
        # MM is zero-based in Dukascopy paths
        return (f"{_BASE_URL}/{symbol}/"
                f"{day.year:04d}/{day.month - 1:02d}/{day.day:02d}/"
                f"BID_candles_min_1.bi5")

    async def _fetch_day_raw(self, symbol: str, day: datetime,
                             progress: _DayProgress) -> bytes:
        """Download one day's bi5 file. Returns the raw (compressed) bytes,
        or b"" if Dukascopy responds with 404 / empty (e.g. far past)."""
        url = self._build_url(symbol, day)
        sess = await self._ensure_session()
        last_err: Optional[BaseException] = None
        for attempt in range(self.retries):
            await self._rate.acquire()
            try:
                async with sess.get(url, timeout=aiohttp.ClientTimeout(total=self.timeout_s)) as resp:
                    if resp.status == 200:
                        raw = await resp.read()
                        progress.bytes_downloaded += len(raw)
                        return raw
                    if resp.status == 404:
                        return b""
                    if resp.status in (429, 418, 503, 502, 504):
                        last_err = ProviderError(f"HTTP {resp.status} (transient) on {url}")
                        await asyncio.sleep(self.backoff_base ** (attempt + 1) * 2.0)
                        continue
                    body = await resp.read()
                    last_err = ProviderError(
                        f"HTTP {resp.status} on {url}: {body[:200]!r}"
                    )
                    await asyncio.sleep(self.backoff_base ** attempt)
            except (aiohttp.ClientError, asyncio.TimeoutError, asyncio.CancelledError) as e:
                last_err = ProviderError(f"{type(e).__name__}: {e} on {url}")
                await asyncio.sleep(self.backoff_base ** attempt)
            except Exception as e:
                last_err = ProviderError(f"unexpected {type(e).__name__}: {e} on {url}")
                await asyncio.sleep(self.backoff_base ** attempt)
        raise ProviderError(f"giving up after {self.retries} attempts: {last_err}")

    @staticmethod
    def _decode_day(raw: bytes, day_utc: datetime, pip: float) -> np.ndarray:
        """Decode one day's bi5 into a structured numpy array of M1 candles.

        Returns array of shape (N, 6): [ts_ms, open, high, low, close, volume]
        with all-zero candles already dropped.
        """
        if not raw:
            return np.empty((0, 6), dtype=np.float64)
        try:
            data = lzma.decompress(raw)
        except lzma.LZMAError:
            return np.empty((0, 6), dtype=np.float64)
        n = len(data) // _RECORD_SIZE
        if n == 0:
            return np.empty((0, 6), dtype=np.float64)
        out = np.empty((n, 6), dtype=np.float64)
        day_ms = int(day_utc.replace(tzinfo=timezone.utc).timestamp() * 1000)
        # vectorise: parse all records in one pass via numpy structured dtype
        struct_dt = np.dtype([
            ("sec", ">u4"),
            ("o", ">i4"), ("c", ">i4"), ("l", ">i4"), ("h", ">i4"),
            ("v", ">f4"),
        ])
        rec = np.frombuffer(data[:n * _RECORD_SIZE], dtype=struct_dt)
        out[:, 0] = day_ms + rec["sec"].astype(np.int64) * 1000
        out[:, 1] = rec["o"].astype(np.float64) * pip
        out[:, 3] = rec["l"].astype(np.float64) * pip   # note OCLH order
        out[:, 4] = rec["c"].astype(np.float64) * pip
        out[:, 2] = rec["h"].astype(np.float64) * pip
        out[:, 5] = rec["v"].astype(np.float64)
        # Drop minutes that are not real market activity:
        #   - price=0   : Dukascopy's encoding for "no data at all"
        #   - volume=0  : Dukascopy serves stale-price candles during forex
        #     weekend closure (Fri 22:00 UTC → Sun 22:00 UTC) with
        #     O=H=L=C=last Friday close and V=0. Without this filter ~28%
        #     of the year would be flat-price weekend rows that pass every
        #     OHLC / cross-tf consistency check trivially and pollute
        #     training with "price never changes" samples.
        mask = (out[:, 1] > 0) & (out[:, 4] > 0) & (out[:, 5] > 0)
        return out[mask]

    # --- aggregation M1 -> {5m, 15m, 30m, 1h} -----------------------------

    @staticmethod
    def _aggregate(m1: np.ndarray, tf_minutes: int) -> np.ndarray:
        """Aggregate M1 candles into bigger-timeframe candles.

        Args:
            m1 : (N, 6) array of [ts_ms, o, h, l, c, v] from _decode_day.
            tf_minutes : target timeframe in minutes (5/15/30/60).

        Returns (M, 6) aggregated, ts_ms aligned to start-of-bar.
        """
        if m1.shape[0] == 0:
            return np.empty((0, 6), dtype=np.float64)
        bar_ms = tf_minutes * 60 * 1000
        bucket = (m1[:, 0].astype(np.int64) // bar_ms) * bar_ms
        # group by bucket. We rely on m1 being sorted ascending by ts.
        unique_buckets, first_idx = np.unique(bucket, return_index=True)
        # numpy.unique returns sorted unique; we need the index of the
        # FIRST occurrence and LAST occurrence to extract open/close.
        last_idx = np.r_[first_idx[1:] - 1, m1.shape[0] - 1]
        n = unique_buckets.shape[0]
        out = np.empty((n, 6), dtype=np.float64)
        out[:, 0] = unique_buckets
        out[:, 1] = m1[first_idx, 1]                      # open
        out[:, 4] = m1[last_idx, 4]                       # close
        # For high/low/volume we need per-bucket reduce. np.add.reduceat
        # works on consecutive equal buckets (which they are because sort).
        # Compute reduceat over the contiguous slices defined by first_idx.
        out[:, 2] = np.maximum.reduceat(m1[:, 2], first_idx)   # high
        out[:, 3] = np.minimum.reduceat(m1[:, 3], first_idx)   # low
        out[:, 5] = np.add.reduceat(m1[:, 5], first_idx)       # volume
        return out

    # --- public: fetch one (symbol, timeframe) ---------------------------

    async def fetch_ohlcv(
        self,
        spec: FetchSpec,
        progress: Optional[_DayProgress] = None,
    ) -> pd.DataFrame:
        if spec.timeframe not in self.supported_timeframes:
            raise ProviderError(
                f"DukascopyProvider only supports {self.supported_timeframes}, "
                f"got {spec.timeframe!r}"
            )

        # Plan: download M1 for every UTC date that intersects [start_ms, end_ms).
        # We download once per (symbol, day) and aggregate to all timeframes
        # the caller needs in a higher-level orchestrator (see fetch_all_timeframes).
        # Here: fetch + aggregate to ONE timeframe.
        m1 = await self._fetch_m1_range(spec.symbol, spec.start_ms, spec.end_ms, progress)
        agg = self._aggregate(m1, _TF_MINUTES[spec.timeframe])
        df = pd.DataFrame(agg, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = df["timestamp"].astype(np.int64)
        for c in ("open", "high", "low", "close", "volume"):
            df[c] = df[c].astype(np.float64)
        # bound exactly to [start, end)
        df = df[(df["timestamp"] >= spec.start_ms) & (df["timestamp"] < spec.end_ms)]
        df.sort_values("timestamp", inplace=True, kind="mergesort")
        df.drop_duplicates(subset=["timestamp"], keep="last", inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    async def _fetch_m1_range(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        progress: Optional[_DayProgress],
    ) -> np.ndarray:
        """Download all M1 candles in [start_ms, end_ms) for `symbol`.
        Returns concatenated (N, 6) array. Uses internal day-level concurrency."""
        pip = _pip_multiplier(symbol)
        start_dt = datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0)
        end_dt = datetime.fromtimestamp((end_ms - 1) / 1000, tz=timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0)
        days: List[datetime] = []
        d = start_dt
        while d <= end_dt:
            days.append(d)
            d = d + timedelta(days=1)
        if progress is not None:
            progress.days_total = len(days)
            progress.status = "downloading"

        chunks: List[np.ndarray] = [np.empty((0, 6), dtype=np.float64)] * len(days)

        async def worker(i: int, day: datetime) -> None:
            async with self._sem:
                raw = await self._fetch_day_raw(symbol, day, progress) \
                    if progress is not None else await self._fetch_day_raw(symbol, day, _DayProgress(symbol=symbol))
                arr = self._decode_day(raw, day, pip)
                chunks[i] = arr
                if progress is not None:
                    progress.days_done += 1
                    progress.candles_collected += arr.shape[0]

        await asyncio.gather(*(worker(i, d) for i, d in enumerate(days)))
        if progress is not None:
            progress.status = "done"
        if not chunks:
            return np.empty((0, 6), dtype=np.float64)
        return np.concatenate(chunks, axis=0)

    # --- shortcut: fetch ALL configured timeframes for one symbol --------
    # Downloads M1 ONCE per day and aggregates to every requested timeframe.
    # This is what the orchestrator actually calls (~Nx faster than fetching
    # each timeframe independently).

    async def fetch_all_timeframes(
        self,
        symbol: str,
        timeframes: Sequence[str],
        start_ms: int,
        end_ms: int,
        progress: Optional[_DayProgress] = None,
    ) -> Dict[str, pd.DataFrame]:
        m1 = await self._fetch_m1_range(symbol, start_ms, end_ms, progress)
        out: Dict[str, pd.DataFrame] = {}
        for tf in timeframes:
            if tf not in _TF_MINUTES:
                raise ProviderError(f"unknown timeframe {tf!r} for Dukascopy")
            agg = self._aggregate(m1, _TF_MINUTES[tf])
            df = pd.DataFrame(agg, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df["timestamp"] = df["timestamp"].astype(np.int64)
            for c in ("open", "high", "low", "close", "volume"):
                df[c] = df[c].astype(np.float64)
            df = df[(df["timestamp"] >= start_ms) & (df["timestamp"] < end_ms)]
            df.sort_values("timestamp", inplace=True, kind="mergesort")
            df.drop_duplicates(subset=["timestamp"], keep="last", inplace=True)
            df.reset_index(drop=True, inplace=True)
            out[tf] = df
        return out
