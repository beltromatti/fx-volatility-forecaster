"""
Custom TUI primitives for the FX Volatility Forecaster.

We deliberately do NOT use rich.progress / tqdm. Every progress widget
in the project is hand-built from rich's lower-level primitives (Live,
Layout, Panel, Table, Text) plus Unicode block characters, so the
console experience is unified across data download, training, test and
predict, and so we have full control over what gets displayed.

Three main building blocks:
    UnicodeBar     - a single coloured progress bar with eta/rate
    Sparkline      - inline little chart from a rolling buffer of floats
    LiveScreen     - context manager wrapping rich.live.Live so callers
                     don't have to know the Rich API
"""

from __future__ import annotations

import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.layout import Layout
from rich.align import Align
from rich.rule import Rule


# A single shared rich Console; created lazily so importing this module is cheap.
_console: Optional[Console] = None


def get_console() -> Console:
    global _console
    if _console is None:
        _console = Console(highlight=False, soft_wrap=False)
    return _console


def stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


# =============================================================================
# Unicode progress bar
# =============================================================================

_BLOCK_CHARS = " ▏▎▍▌▋▊▉█"   # 8 sub-cell glyphs


def _render_bar_line(progress: float, width: int) -> str:
    """Render a sub-cell-precise unicode bar. progress in [0,1]."""
    progress = max(0.0, min(1.0, progress))
    full_units = progress * width
    full_cells = int(full_units)
    remainder = full_units - full_cells
    sub_idx = int(remainder * (len(_BLOCK_CHARS) - 1))
    bar = "█" * full_cells
    if full_cells < width:
        bar += _BLOCK_CHARS[sub_idx]
        bar += " " * (width - full_cells - 1)
    return bar


@dataclass
class UnicodeBar:
    """A self-contained progress bar widget. Call .update(current) to
    advance, then .render() to get a Rich Text. Tracks ETA and rate."""

    total: int
    desc: str = ""
    width: int = 40
    unit: str = "it"
    style_done: str = "bold cyan"
    style_remaining: str = "grey39"

    current: int = 0
    started_at: float = field(default_factory=time.time)
    last_t: float = field(default_factory=time.time)
    last_n: int = 0
    rate_ema: float = 0.0
    _ema_alpha: float = 0.2

    def update(self, current: int) -> None:
        now = time.time()
        dn = max(0, current - self.last_n)
        dt = max(1e-6, now - self.last_t)
        inst_rate = dn / dt
        if self.rate_ema == 0:
            self.rate_ema = inst_rate
        else:
            self.rate_ema = self._ema_alpha * inst_rate + (1 - self._ema_alpha) * self.rate_ema
        self.last_t = now
        self.last_n = current
        self.current = current

    def advance(self, n: int = 1) -> None:
        self.update(self.current + n)

    @property
    def progress(self) -> float:
        if self.total <= 0:
            return 0.0
        return self.current / self.total

    @property
    def eta_s(self) -> float:
        if self.rate_ema <= 0:
            return float("inf")
        remaining = max(0, self.total - self.current)
        return remaining / self.rate_ema

    def render(self) -> Text:
        # --- bar body
        full_units = self.progress * self.width
        full_cells = int(full_units)
        remainder = full_units - full_cells
        sub_idx = int(remainder * (len(_BLOCK_CHARS) - 1))

        done_part = "█" * full_cells
        sub_char = ""
        if full_cells < self.width and remainder > 0:
            sub_char = _BLOCK_CHARS[sub_idx]
        rem_cells = self.width - full_cells - (1 if sub_char else 0)
        rem_part = "─" * max(0, rem_cells)

        # --- right-side metadata
        pct = f"{self.progress*100:5.1f}%"
        cur_total = f"{self.current:>9d}/{self.total:<9d}"
        rate_str = f"{self.rate_ema:7.2f} {self.unit}/s"
        if math.isfinite(self.eta_s):
            eta_str = _fmt_secs(self.eta_s)
        else:
            eta_str = "  --:--"

        t = Text()
        if self.desc:
            t.append(f"{self.desc:<24}", style="bold white")
        t.append("│", style="grey50")
        t.append(done_part, style=self.style_done)
        if sub_char:
            t.append(sub_char, style=self.style_done)
        t.append(rem_part, style=self.style_remaining)
        t.append("│ ", style="grey50")
        t.append(pct, style="bold yellow")
        t.append("  ")
        t.append(cur_total, style="white")
        t.append("  ")
        t.append(rate_str, style="green")
        t.append("  ETA ")
        t.append(eta_str, style="magenta")
        return t


def _fmt_secs(s: float) -> str:
    if not math.isfinite(s):
        return "--:--"
    s = max(0, int(s))
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


# =============================================================================
# Sparkline from a rolling buffer
# =============================================================================

_SPARK_CHARS = "▁▂▃▄▅▆▇█"


def sparkline(values: Sequence[float], width: int = 40) -> str:
    if not values:
        return " " * width
    vs = list(values)[-width:]
    lo, hi = min(vs), max(vs)
    if hi - lo < 1e-12:
        return _SPARK_CHARS[0] * len(vs) + " " * (width - len(vs))
    out = []
    for v in vs:
        idx = int((v - lo) / (hi - lo) * (len(_SPARK_CHARS) - 1))
        out.append(_SPARK_CHARS[idx])
    return "".join(out) + " " * (width - len(vs))


# =============================================================================
# Live screen wrapper
# =============================================================================

class LiveScreen:
    """Context manager: while open, rich.live.Live owns the terminal and
    the caller can swap in arbitrary renderables via .update(renderable).
    """

    def __init__(self, refresh_per_second: int = 8, transient: bool = False):
        self.refresh_per_second = refresh_per_second
        self.transient = transient
        self._live: Optional[Live] = None

    def __enter__(self) -> "LiveScreen":
        console = get_console()
        self._live = Live(
            "",
            console=console,
            refresh_per_second=self.refresh_per_second,
            transient=self.transient,
            redirect_stdout=False,
            redirect_stderr=False,
        )
        self._live.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._live is not None:
            self._live.__exit__(exc_type, exc, tb)
            self._live = None

    def update(self, renderable) -> None:
        if self._live is not None:
            self._live.update(renderable)


# =============================================================================
# Convenience text logger lines
# =============================================================================

def info(msg: str) -> None:
    get_console().print(f"[grey50]{stamp()}[/grey50] [bold cyan]·[/bold cyan] {msg}")


def warn(msg: str) -> None:
    get_console().print(f"[grey50]{stamp()}[/grey50] [bold yellow]![/bold yellow] {msg}")


def err(msg: str) -> None:
    get_console().print(f"[grey50]{stamp()}[/grey50] [bold red]x[/bold red] {msg}")


def ok(msg: str) -> None:
    get_console().print(f"[grey50]{stamp()}[/grey50] [bold green]✓[/bold green] {msg}")


def section(title: str) -> None:
    get_console().print()
    get_console().rule(f"[bold white]{title}[/bold white]", style="cyan")


# =============================================================================
# Reusable composable widgets
# =============================================================================

def kv_table(title: str, items: Iterable[Tuple[str, str]]) -> Panel:
    t = Table.grid(padding=(0, 2))
    t.add_column(style="bold white", justify="right", no_wrap=True)
    t.add_column(style="cyan")
    for k, v in items:
        t.add_row(k, v)
    return Panel(t, title=title, border_style="grey50", padding=(0, 1))


def metrics_table(
    title: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[str]],
    header_style: str = "bold magenta",
    border: str = "grey50",
) -> Panel:
    t = Table(show_header=True, header_style=header_style, border_style=border, expand=True)
    for c in columns:
        t.add_column(c, justify="right")
    for r in rows:
        t.add_row(*r)
    return Panel(t, title=title, border_style=border, padding=(0, 1))


def log_lines_panel(title: str, lines: Iterable[str], max_lines: int = 12) -> Panel:
    body = Text("\n".join(list(lines)[-max_lines:]) or " ", style="white")
    return Panel(body, title=title, border_style="grey50", padding=(0, 1))


def sparkline_panel(title: str, values: Sequence[float], width: int = 60, suffix: str = "") -> Panel:
    body = Text()
    body.append(sparkline(values, width=width), style="bold green")
    if values:
        body.append(f"   last={values[-1]:.6f}{suffix}", style="white")
    return Panel(body, title=title, border_style="grey50", padding=(0, 1))


# =============================================================================
# Rolling buffer helper
# =============================================================================

@dataclass
class RollingBuffer:
    capacity: int
    _q: Deque[float] = field(default_factory=deque)

    def push(self, v: float) -> None:
        if len(self._q) == self.capacity:
            self._q.popleft()
        self._q.append(float(v))

    def values(self) -> List[float]:
        return list(self._q)

    def last(self) -> Optional[float]:
        return self._q[-1] if self._q else None

    def __len__(self) -> int:
        return len(self._q)
