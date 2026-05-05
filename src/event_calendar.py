"""Hardcoded macro event calendar for v5+ runs.

Public surface:
    event_dates(name)       -> sorted np.array of UTC ms timestamps for the event
    distances_to_events(name, ts_ms_array, max_hours)
                            -> (hours_to_next, hours_since_last) arrays

Currently implemented events:
    - "fomc"  : US Federal Reserve FOMC meeting decision dates.
                Hardcoded from publicly published Fed schedule. Times of day
                vary (typically ~18:00 UTC for the statement, ~18:30 UTC press
                conference) — we anchor every event at 18:00 UTC of its date.
    - "nfp"   : US Non-Farm Payroll release. Released the FIRST FRIDAY of
                every month at 13:30 UTC (= 08:30 ET). DERIVED automatically
                across the configured date range, no scraping required.

Adding more events later (ECB / BOE / BOJ / CPI) is additive: write a date
list or a derivation function, register it in EVENT_REGISTRY.

NOTE: keeping the date table here (in code, not in a CSV) is deliberate.
  - These dates are public and stable (no risk of stale data).
  - One source of truth.
  - Easy to extend by editing the list.
"""

from __future__ import annotations

import calendar as _cal
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Tuple

import numpy as np


HOUR_MS = 3_600_000


def _utc_ms(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    return int(
        datetime(year, month, day, hour, minute, tzinfo=timezone.utc).timestamp() * 1000
    )


# =============================================================================
# FOMC meeting dates  (8 / year, anchored at 18:00 UTC of decision day)
# Source: Federal Reserve Board public schedule, January 2016 → April 2026.
# Each meeting is multi-day; we use the LAST day (statement release day).
# =============================================================================

_FOMC_DAYS_RAW: List[Tuple[int, int, int]] = [
    # 2016
    (2016, 1, 27), (2016, 3, 16), (2016, 4, 27), (2016, 6, 15),
    (2016, 7, 27), (2016, 9, 21), (2016, 11, 2), (2016, 12, 14),
    # 2017
    (2017, 2, 1), (2017, 3, 15), (2017, 5, 3), (2017, 6, 14),
    (2017, 7, 26), (2017, 9, 20), (2017, 11, 1), (2017, 12, 13),
    # 2018
    (2018, 1, 31), (2018, 3, 21), (2018, 5, 2), (2018, 6, 13),
    (2018, 8, 1), (2018, 9, 26), (2018, 11, 8), (2018, 12, 19),
    # 2019
    (2019, 1, 30), (2019, 3, 20), (2019, 5, 1), (2019, 6, 19),
    (2019, 7, 31), (2019, 9, 18), (2019, 10, 30), (2019, 12, 11),
    # 2020
    (2020, 1, 29), (2020, 3, 3), (2020, 3, 15),  # 3/15 = emergency cut
    (2020, 4, 29), (2020, 6, 10), (2020, 7, 29), (2020, 9, 16),
    (2020, 11, 5), (2020, 12, 16),
    # 2021
    (2021, 1, 27), (2021, 3, 17), (2021, 4, 28), (2021, 6, 16),
    (2021, 7, 28), (2021, 9, 22), (2021, 11, 3), (2021, 12, 15),
    # 2022
    (2022, 1, 26), (2022, 3, 16), (2022, 5, 4), (2022, 6, 15),
    (2022, 7, 27), (2022, 9, 21), (2022, 11, 2), (2022, 12, 14),
    # 2023
    (2023, 2, 1), (2023, 3, 22), (2023, 5, 3), (2023, 6, 14),
    (2023, 7, 26), (2023, 9, 20), (2023, 11, 1), (2023, 12, 13),
    # 2024
    (2024, 1, 31), (2024, 3, 20), (2024, 5, 1), (2024, 6, 12),
    (2024, 7, 31), (2024, 9, 18), (2024, 11, 7), (2024, 12, 18),
    # 2025
    (2025, 1, 29), (2025, 3, 19), (2025, 5, 7), (2025, 6, 18),
    (2025, 7, 30), (2025, 9, 17), (2025, 10, 29), (2025, 12, 10),
    # 2026 (scheduled)
    (2026, 1, 28), (2026, 3, 18), (2026, 4, 29),
]


def _fomc_dates() -> np.ndarray:
    return np.array(
        sorted(_utc_ms(y, m, d, hour=18, minute=0) for (y, m, d) in _FOMC_DAYS_RAW),
        dtype=np.int64,
    )


# =============================================================================
# NFP release dates (first Friday of every month at 13:30 UTC = 08:30 ET).
# Derived automatically — no manual list needed.
# =============================================================================

def _nfp_dates(start_year: int = 2015, end_year: int = 2027) -> np.ndarray:
    out: List[int] = []
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            # find the first Friday of the month
            cal = _cal.Calendar(firstweekday=0)  # Monday=0
            for d in cal.itermonthdates(year, month):
                if d.month == month and d.weekday() == 4:  # Friday
                    out.append(_utc_ms(d.year, d.month, d.day, hour=13, minute=30))
                    break
    return np.array(sorted(out), dtype=np.int64)


# =============================================================================
# Registry + public API
# =============================================================================

EVENT_REGISTRY: Dict[str, Callable[[], np.ndarray]] = {
    "fomc": _fomc_dates,
    "nfp":  _nfp_dates,
}


def event_dates(name: str) -> np.ndarray:
    if name not in EVENT_REGISTRY:
        raise ValueError(f"unknown event {name!r}; registered: {list(EVENT_REGISTRY)}")
    return EVENT_REGISTRY[name]()


def distances_to_event(
    name: str,
    ts_ms: np.ndarray,
    max_hours: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """For each timestamp in `ts_ms`, return:
        hours_to_next    : hours until the next scheduled event (≥0)
        hours_since_last : hours since the most recent past event (≥0)
    Both are clipped at `max_hours`. If no event lies in range, the value
    is set to `max_hours` (saturating, easy for the model to learn).
    """
    ev = event_dates(name)
    ts = np.asarray(ts_ms, dtype=np.int64)
    max_ms = int(max_hours) * HOUR_MS

    # next event after ts (strict >)
    idx_next = np.searchsorted(ev, ts, side="right")
    next_valid = idx_next < ev.shape[0]
    next_ts = np.where(next_valid, ev[np.minimum(idx_next, ev.shape[0] - 1)], ts + max_ms)
    delta_next = np.maximum(next_ts - ts, 0)
    hours_to_next = np.minimum(delta_next, max_ms) / HOUR_MS

    # last event at or before ts (≤)
    idx_last = np.searchsorted(ev, ts, side="right") - 1
    last_valid = idx_last >= 0
    last_ts = np.where(last_valid, ev[np.maximum(idx_last, 0)], ts - max_ms)
    delta_last = np.maximum(ts - last_ts, 0)
    hours_since_last = np.minimum(delta_last, max_ms) / HOUR_MS

    return hours_to_next.astype(np.float64), hours_since_last.astype(np.float64)


def event_feature_columns(events: List[str]) -> List[str]:
    """Returns the wide-CSV column names emitted for a given event list,
    in the order they should appear AFTER the macro columns."""
    cols: List[str] = []
    for ev in events:
        cols.append(f"event_{ev}_to_next_h")
        cols.append(f"event_{ev}_since_last_h")
    return cols
