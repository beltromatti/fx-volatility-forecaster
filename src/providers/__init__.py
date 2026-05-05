"""Data providers — pluggable sources of historical OHLCV / macro data.

Public surface:
    Provider                : abstract interface every source implements
    DukascopyProvider       : free no-login forex M1 via Dukascopy bi5 archives
    YFinanceProvider        : free no-login macro / equities daily via yfinance
"""

from .base import Provider, ProviderError
from .dukascopy import DukascopyProvider
from .histdata import HistDataProvider
from .yfinance_provider import YFinanceProvider

__all__ = ["Provider", "ProviderError",
           "DukascopyProvider", "HistDataProvider", "YFinanceProvider"]
