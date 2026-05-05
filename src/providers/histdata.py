"""HistData.com forex provider — fast yearly-bundle download.

Uses the `histdatacom` library (PyPI) under the hood, invoked as a
subprocess per (pair, year). HistData serves M1 bars in YEARLY zip
files (~20 MB each, ~370k rows), which is dramatically fewer requests
than Dukascopy's per-day .bi5 files:

    Dukascopy : 10 pairs × 10 years × 365 days = 36,500 file downloads
    HistData  : 10 pairs × 10 years × 1 file/yr = ~100 file downloads

Empirical: ~1.5s per (pair, year) including HistData's JS-token handshake.
With max_concurrent=8, a full 10y × 10-pair download completes in
~1-3 minutes (vs ~60-120 min for Dukascopy).

Caveats vs Dukascopy:
  - Volume column is ALWAYS 0 in HistData (they don't serve it).
    The orchestrator must adapt: don't rely on volume>0 for weekend
    filtering. HistData already excludes weekends from the M1 stream.
  - Timestamps are in EST/EDT (US Eastern Time, with DST!) — must be
    converted to UTC before downstream processing.
  - HistData covers from ~2000 onwards for major pairs (more than
    enough for our 10-year window).

Output schema is identical to the canonical Provider contract:
    columns: timestamp(int64 UTC ms), open, high, low, close, volume(=0)
"""

from __future__ import annotations

import asyncio
import csv
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytz                # already a transitive dep of pandas

from .base import FetchSpec, Provider, ProviderError


_TF_MINUTES: Dict[str, int] = {"5m": 5, "15m": 15, "30m": 30, "1h": 60}
_ET = pytz.timezone("US/Eastern")    # HistData publishes in ET (with DST)


@dataclass
class _PairProgress:
    """Per-symbol mutable progress reported to the orchestrator
    (kept structurally identical to the Dukascopy progress object so
    src/data.py's TUI doesn't need a per-provider branch)."""
    symbol: str
    days_total: int = 0          # total years in range (for Dukascopy parity)
    days_done: int = 0           # years successfully downloaded
    bytes_downloaded: int = 0
    candles_collected: int = 0
    started_at: float = field(default_factory=time.time)
    rate_ema: float = 0.0
    status: str = "queued"
    error: Optional[str] = None


class HistDataProvider(Provider):
    """Forex OHLCV via HistData.com (yearly M1 bundles)."""

    name = "histdata"
    supported_timeframes = ("5m", "15m", "30m", "1h")

    def __init__(
        self,
        max_concurrent: int = 8,
        timeout_s: int = 300,        # full year zip can take ~60s
        retries: int = 3,
        cache_dir: Optional[Path] = None,
    ):
        self.max_concurrent = max_concurrent
        self.timeout_s = timeout_s
        self.retries = retries
        self._sem = asyncio.Semaphore(max_concurrent)
        # Persistent on-disk cache: HistData yearly files don't change
        # once written, so subsequent runs hit local cache and are ~instant.
        self.cache_dir = Path(cache_dir) if cache_dir is not None else (
            Path(__file__).resolve().parents[2] / "data" / "_histdata_cache"
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    async def close(self) -> None:
        return None

    # ------------------------------------------------------------------
    # Single (pair, year) download via histdatacom subprocess
    # ------------------------------------------------------------------

    def _year_dir(self, symbol: str, year: int) -> Path:
        return self.cache_dir / "data" / "ASCII" / "M1" / symbol.lower() / str(year)

    def _list_year_csvs(self, symbol: str, year: int) -> List[Path]:
        """Return all CSVs HistData wrote for (symbol, year), in
        chronological order. HistData writes either ONE yearly file
        (`DAT_ASCII_<SYM>_M1_<YYYY>.csv`) for past years, OR multiple
        monthly files (`<MONTH>/DAT_ASCII_<SYM>_M1_<YYYY><MM>.csv`) for
        the current year."""
        d = self._year_dir(symbol, year)
        if not d.exists():
            return []
        # yearly file
        yearly = d / f"DAT_ASCII_{symbol.upper()}_M1_{year}.csv"
        if yearly.exists() and yearly.stat().st_size > 0:
            return [yearly]
        # monthly files in subdirs
        out: List[Tuple[int, Path]] = []
        for month_dir in d.iterdir():
            if not month_dir.is_dir():
                continue
            try:
                m = int(month_dir.name)
            except ValueError:
                continue
            for f in month_dir.glob(f"DAT_ASCII_{symbol.upper()}_M1_*.csv"):
                if f.stat().st_size > 0:
                    out.append((m, f))
        out.sort(key=lambda x: x[0])
        return [p for _, p in out]

    async def _ensure_year(self, symbol: str, year: int) -> List[Path]:
        """Ensure the (pair, year) CSV(s) are on disk. Idempotent.
        Returns the list of CSVs (1 file for past years, N monthly files
        for the current year). Raises if histdatacom failed AND we have
        no usable cache for that year."""
        # Cache hit?
        existing = self._list_year_csvs(symbol, year)
        if existing:
            return existing

        # Determine month range: for COMPLETE past years pass full
        # 01..12 (HistData ignores months that don't exist yet); for the
        # current year, pass 01..<last complete month> to avoid noisy
        # 404s on future months.
        now = datetime.now(timezone.utc)
        if year < now.year:
            start_mo, end_mo = 1, 12
        elif year == now.year:
            # last complete month = previous month relative to today
            start_mo = 1
            end_mo = max(1, now.month - 1)
            if end_mo < start_mo:
                # we're in January, no complete month yet for this year
                return []
        else:
            return []

        last_err: Optional[BaseException] = None
        for attempt in range(self.retries):
            try:
                proc = await asyncio.create_subprocess_exec(
                    sys.executable, "-m", "histdatacom",
                    "-p", symbol.lower(),
                    "-f", "ascii",
                    "-t", "1-minute-bar-quotes",
                    "-s", f"{year}-{start_mo:02d}",
                    "-e", f"{year}-{end_mo:02d}",
                    cwd=str(self.cache_dir),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    _, stderr = await asyncio.wait_for(proc.communicate(), timeout=self.timeout_s)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    last_err = ProviderError(f"histdatacom timeout for {symbol} {year}")
                    continue
                if proc.returncode != 0:
                    last_err = ProviderError(
                        f"histdatacom rc={proc.returncode} for {symbol} {year}: "
                        f"{(stderr or b'').decode(errors='replace')[:200]}"
                    )
                    await asyncio.sleep(2.0)
                    continue
                got = self._list_year_csvs(symbol, year)
                if got:
                    return got
                last_err = ProviderError(f"histdatacom OK but no files for {symbol} {year}")
                await asyncio.sleep(1.0)
            except Exception as e:
                last_err = e
                await asyncio.sleep(2.0)
        raise ProviderError(f"giving up on {symbol} {year}: {last_err}")

    # ------------------------------------------------------------------
    # CSV parsing + ET → UTC conversion + aggregation
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_yearly_csv(path: Path) -> np.ndarray:
        """Return (N, 6) float64 array of [ts_ms_utc, o, h, l, c, v=0].
        HistData CSV format: 'YYYYMMDD HHMMSS;O;H;L;C;V'"""
        if not path.exists() or path.stat().st_size == 0:
            return np.empty((0, 6), dtype=np.float64)
        # pandas reads ~370k rows in ~0.5s
        df = pd.read_csv(
            path, sep=";", header=None,
            names=["dt", "o", "h", "l", "c", "v"],
            dtype={"dt": str, "o": np.float64, "h": np.float64,
                   "l": np.float64, "c": np.float64, "v": np.float64},
        )
        # Parse 'YYYYMMDD HHMMSS' → naive datetime in ET
        et = pd.to_datetime(df["dt"], format="%Y%m%d %H%M%S")
        # localise to ET (handles DST automatically for unambiguous times),
        # then convert to UTC, then to ms since epoch
        try:
            et_aware = et.dt.tz_localize(_ET, ambiguous="NaT", nonexistent="shift_forward")
        except Exception:
            # fallback: assume EST (UTC-5) if tz_localize fails
            et_aware = et.dt.tz_localize("Etc/GMT+5")
        utc_aware = et_aware.dt.tz_convert("UTC")
        # pandas 3.x removed Series.view; use the numpy underlying array
        ts_ns = utc_aware.dt.tz_convert(None).values.astype("datetime64[ns]").astype("int64")
        ts_ms = (ts_ns // 1_000_000)
        out = np.empty((df.shape[0], 6), dtype=np.float64)
        out[:, 0] = ts_ms
        out[:, 1] = df["o"].to_numpy()
        out[:, 2] = df["h"].to_numpy()
        out[:, 3] = df["l"].to_numpy()
        out[:, 4] = df["c"].to_numpy()
        out[:, 5] = 0.0   # HistData has no real volume
        # drop ambiguous-DST NaT rows
        ok = ~np.isnan(out[:, 0])
        return out[ok]

    @staticmethod
    def _aggregate(m1: np.ndarray, tf_minutes: int) -> np.ndarray:
        """Aggregate M1 → bigger timeframe. Same logic as Dukascopy provider."""
        if m1.shape[0] == 0:
            return np.empty((0, 6), dtype=np.float64)
        bar_ms = tf_minutes * 60 * 1000
        bucket = (m1[:, 0].astype(np.int64) // bar_ms) * bar_ms
        unique_buckets, first_idx = np.unique(bucket, return_index=True)
        last_idx = np.r_[first_idx[1:] - 1, m1.shape[0] - 1]
        n = unique_buckets.shape[0]
        out = np.empty((n, 6), dtype=np.float64)
        out[:, 0] = unique_buckets
        out[:, 1] = m1[first_idx, 1]
        out[:, 4] = m1[last_idx, 4]
        out[:, 2] = np.maximum.reduceat(m1[:, 2], first_idx)
        out[:, 3] = np.minimum.reduceat(m1[:, 3], first_idx)
        out[:, 5] = np.add.reduceat(m1[:, 5], first_idx)
        return out

    # ------------------------------------------------------------------
    # Public: download all years in [start_ms, end_ms) for one symbol,
    # aggregate to ALL the requested timeframes in one pass.
    # ------------------------------------------------------------------

    async def fetch_all_timeframes(
        self,
        symbol: str,
        timeframes: Sequence[str],
        start_ms: int,
        end_ms: int,
        progress: Optional[_PairProgress] = None,
    ) -> Dict[str, pd.DataFrame]:
        for tf in timeframes:
            if tf not in _TF_MINUTES:
                raise ProviderError(f"unknown timeframe {tf!r} for HistData")

        start_dt = datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc)
        end_dt = datetime.fromtimestamp((end_ms - 1) / 1000, tz=timezone.utc)
        years = list(range(start_dt.year, end_dt.year + 1))
        if progress is not None:
            progress.days_total = len(years)   # we report YEARS in days_total for parity
            progress.status = "downloading"

        # Sequential within one pair (subprocess overhead per call); the
        # outer orchestrator parallelises across pairs.
        m1_chunks: List[np.ndarray] = []
        for year in years:
            async with self._sem:
                csv_paths = await self._ensure_year(symbol, year)
                year_arrays: List[np.ndarray] = []
                for csv_path in csv_paths:
                    if progress is not None:
                        progress.bytes_downloaded += int(csv_path.stat().st_size)
                    arr = self._parse_yearly_csv(csv_path)
                    year_arrays.append(arr)
                    if progress is not None:
                        progress.candles_collected += int(arr.shape[0])
                if year_arrays:
                    m1_chunks.append(np.concatenate(year_arrays, axis=0))
                if progress is not None:
                    progress.days_done += 1

        m1 = np.concatenate(m1_chunks, axis=0) if m1_chunks else np.empty((0, 6), dtype=np.float64)
        # bound to the requested range
        if m1.shape[0]:
            mask = (m1[:, 0] >= start_ms) & (m1[:, 0] < end_ms)
            m1 = m1[mask]

        out: Dict[str, pd.DataFrame] = {}
        for tf in timeframes:
            agg = self._aggregate(m1, _TF_MINUTES[tf])
            df = pd.DataFrame(agg, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df["timestamp"] = df["timestamp"].astype(np.int64)
            for c in ("open", "high", "low", "close", "volume"):
                df[c] = df[c].astype(np.float64)
            df.sort_values("timestamp", inplace=True, kind="mergesort")
            df.drop_duplicates(subset=["timestamp"], keep="last", inplace=True)
            df.reset_index(drop=True, inplace=True)
            out[tf] = df

        if progress is not None:
            progress.status = "done"
        return out

    async def fetch_ohlcv(self, spec: FetchSpec) -> pd.DataFrame:
        # convenience: single-timeframe wrapper
        return (await self.fetch_all_timeframes(spec.symbol, [spec.timeframe],
                                                 spec.start_ms, spec.end_ms))[spec.timeframe]
