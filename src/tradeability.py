"""Tradeability analysis baked into the evaluation pipeline.

Two completely separate analyses, dispatched by the runtime target type
(model.output_head.target_type):

A) target_type == "log_return"   (v1..v5; directional prediction)
   After the standard evaluate() loop has produced (preds, targets,
   anchors), compute:
     1. Predict-zero baseline per horizon.
     2. Per-horizon dir.acc stratified by predicted magnitude.
     3. Backtest cells (horizon × magnitude_threshold) with edge-after-cost
        and estimated annual P&L. A "BEST" cell is identified by P&L.

B) target_type == "log_abs_return"  (v6+; volatility prediction)
   The signed-direction notion is meaningless (target sign is constant).
   Instead compute:
     1. Predict-mean baseline per horizon (constant prediction = mean
        log-vol of the split for that horizon).
     2. Per-horizon Spearman rank correlation (information coefficient,
        IC) between predicted and realised log-vol.
     3. Per-horizon median-split classifier accuracy (does pred > median
        predict realised > median?) and top-decile vol-lift (realised
        vol on the top-10% predicted divided by population mean).
     4. Per-horizon calibration table (predicted-vol decile → realised
        mean log-vol) — should be monotonic if the model has any signal.
     A "BEST horizon" is the one with the highest IC.

Both analyses land on the same EvaluationResult.tradeability slot;
test.py / train.py branch the rendering on the dataclass type.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


# =============================================================================
# Result dataclasses
# =============================================================================

@dataclass
class BaselineMetrics:
    """Predict-zero baseline (the loss with output ≡ 0)."""
    weighted: float                       # sum_h(MSE_h × w_h)
    per_horizon: List[float]              # MSE per h
    per_horizon_rmse_log: List[float]     # sqrt(MSE) per h
    avg_abs_move_h1_pct: float            # ~|move|/h=1 in %
    avg_abs_move_h24_pct: float


@dataclass
class StratifiedRow:
    horizon: int
    dir_acc_all: float
    dir_acc_top50: float
    dir_acc_top30: float
    dir_acc_top10: float
    dir_acc_top5: float
    n_top10: int


@dataclass
class BacktestCell:
    horizon: int
    quantile: int                         # e.g. 90 = top 10%
    threshold: float                      # |pred| >= this
    n_signals: int
    dir_acc: float                        # in [0,1]
    avg_abs_move: float                   # in log-return units
    edge_per_trade: float                 # (2·dir-1)·avg_move - cost
    trades_per_year: float                # extrapolated to 1y
    pnl_year_pct: float                   # edge × trades × 100
    dir_acc_ci_lo: float
    dir_acc_ci_hi: float


@dataclass
class TradeabilityReport:
    split: str
    target_symbol: Optional[str]          # None when multi-asset
    cost_pip: float
    cost_log: float                       # round-trip cost as log-return
    test_hours: float                     # span of split in hours (for scaling)
    horizon_overlap_correction: bool

    baseline: BaselineMetrics
    stratified: List[StratifiedRow]
    backtest_cells: List[BacktestCell]
    best_cell: Optional[BacktestCell]
    n_positive_cells: int
    mode: str = "directional"             # type discriminator for renderers

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "split": self.split,
            "target_symbol": self.target_symbol,
            "cost_pip": self.cost_pip,
            "cost_log": self.cost_log,
            "test_hours": self.test_hours,
            "horizon_overlap_correction": self.horizon_overlap_correction,
            "baseline_weighted": self.baseline.weighted,
            "baseline_per_horizon_rmse_log": self.baseline.per_horizon_rmse_log,
            "stratified": [s.__dict__ for s in self.stratified],
            "backtest_cells": [c.__dict__ for c in self.backtest_cells],
            "best_cell": self.best_cell.__dict__ if self.best_cell else None,
            "n_positive_cells": self.n_positive_cells,
        }


# =============================================================================
# Vol-mode (target_type == "log_abs_return") result containers
# =============================================================================

@dataclass
class VolBaseline:
    """Predict-mean baseline (constant per-horizon = mean of target)."""
    per_horizon_mse: List[float]            # MSE under predict-mean
    weighted_mse: float                     # sum_h(MSE_h × w_h)


@dataclass
class VolHorizonRow:
    horizon: int
    mae_log_vol: float                      # MAE of log-vol prediction
    mean_pred_log_vol: float                # mean predicted log-vol
    mean_true_log_vol: float                # mean realised log-vol
    spearman_ic: float                      # rank corr predicted vs realised
    median_split_accuracy: float            # P(true>med | pred>med), in [0,1]
    top_decile_vol_lift: float              # realised vol of top-10% pred / population mean


@dataclass
class VolCalibrationCell:
    horizon: int
    decile: int                             # 1..D
    mean_pred_log_vol: float
    mean_true_log_vol: float
    n: int


@dataclass
class VolReport:
    split: str
    target_symbol: Optional[str]
    test_hours: float
    eps: float                              # epsilon used inside log|.| (matches dataset)

    baseline: VolBaseline
    horizons: List[VolHorizonRow]
    calibration: List[VolCalibrationCell]
    best_horizon: Optional[VolHorizonRow]   # by IC
    ic_significant_threshold: float
    n_horizons_with_signal: int             # IC > ic_significant_threshold
    mode: str = "vol"                       # type discriminator for renderers

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "split": self.split,
            "target_symbol": self.target_symbol,
            "test_hours": self.test_hours,
            "eps": self.eps,
            "baseline_weighted_mse": self.baseline.weighted_mse,
            "baseline_per_horizon_mse": self.baseline.per_horizon_mse,
            "horizons": [h.__dict__ for h in self.horizons],
            "calibration": [c.__dict__ for c in self.calibration],
            "best_horizon": self.best_horizon.__dict__ if self.best_horizon else None,
            "ic_significant_threshold": self.ic_significant_threshold,
            "n_horizons_with_signal": self.n_horizons_with_signal,
        }


# =============================================================================
# Math
# =============================================================================

def compute_baseline(targets: np.ndarray, h_weights: np.ndarray) -> BaselineMetrics:
    """Predict-zero MSE per horizon + weighted total."""
    H = targets.shape[1]
    per_h_msq = (targets ** 2).mean(axis=0)
    weighted = float((per_h_msq * h_weights).sum())
    per_h_rmse = [float(np.sqrt(per_h_msq[h])) for h in range(H)]
    abs_targets = np.abs(targets)
    return BaselineMetrics(
        weighted=weighted,
        per_horizon=[float(x) for x in per_h_msq],
        per_horizon_rmse_log=per_h_rmse,
        avg_abs_move_h1_pct=float(abs_targets[:, 0].mean()) * 100.0,
        avg_abs_move_h24_pct=float(abs_targets[:, -1].mean()) * 100.0,
    )


def compute_stratified(
    preds: np.ndarray,
    targets: np.ndarray,
    quantiles: Sequence[int] = (50, 70, 90, 95),
) -> List[StratifiedRow]:
    """Per-horizon directional accuracy on the top-quantile-magnitude subsets."""
    H = preds.shape[1]
    rows: List[StratifiedRow] = []
    for h in range(H):
        ph = preds[:, h]
        th = targets[:, h]
        sm = (np.sign(ph) == np.sign(th))
        ap = np.abs(ph)

        def da_above(qval: float) -> Tuple[float, int]:
            thr = float(np.percentile(ap, qval)) if qval > 0 else 0.0
            mask = ap >= thr
            n = int(mask.sum())
            return (float(sm[mask].mean()) if n > 0 else float("nan")), n

        all_dir = float(sm.mean())
        top50, _ = da_above(50)
        top30, _ = da_above(70)
        top10, n10 = da_above(90)
        top5, _ = da_above(95)
        rows.append(StratifiedRow(
            horizon=h + 1,
            dir_acc_all=all_dir,
            dir_acc_top50=top50,
            dir_acc_top30=top30,
            dir_acc_top10=top10,
            dir_acc_top5=top5,
            n_top10=n10,
        ))
    return rows


def compute_backtest_cells(
    preds: np.ndarray,
    targets: np.ndarray,
    horizons: Sequence[int],
    quantiles: Sequence[int],
    cost_log: float,
    test_hours: float,
    horizon_overlap_correction: bool,
    sig_z: float = 2.0,
) -> List[BacktestCell]:
    """For each (horizon, magnitude-quantile) cell, compute the edge and
    estimated annual P&L. `cost_log` is the round-trip cost in log-return units."""
    annual_hours = 365.0 * 24.0
    out: List[BacktestCell] = []
    for h in horizons:
        ph = preds[:, h - 1]
        th = targets[:, h - 1]
        ap = np.abs(ph)
        sm = (np.sign(ph) == np.sign(th))
        at = np.abs(th)
        for q in quantiles:
            thr = float(np.percentile(ap, q)) if q > 0 else 0.0
            mask = ap >= thr
            n_sel = int(mask.sum())
            if n_sel < 30:
                continue
            dir_acc = float(sm[mask].mean())
            avg_move = float(at[mask].mean())
            edge = (2 * dir_acc - 1) * avg_move - cost_log
            # annual scaling: signals at this rate × annual hours / split hours
            # if horizons_overlap_correction: positions held for h hours overlap,
            # so divide by h to get NON-overlapping equivalent trades
            scale_per_year = annual_hours / max(1.0, test_hours)
            base_trades_yr = n_sel * scale_per_year
            trades_yr = base_trades_yr / h if horizon_overlap_correction else base_trades_yr
            pnl_year = edge * trades_yr * 100.0
            se = math.sqrt(0.25 / n_sel) * 100.0
            out.append(BacktestCell(
                horizon=h, quantile=q, threshold=thr, n_signals=n_sel,
                dir_acc=dir_acc, avg_abs_move=avg_move,
                edge_per_trade=edge, trades_per_year=trades_yr, pnl_year_pct=pnl_year,
                dir_acc_ci_lo=max(0.0, dir_acc * 100 - sig_z * se),
                dir_acc_ci_hi=min(100.0, dir_acc * 100 + sig_z * se),
            ))
    return out


# =============================================================================
# Vol-mode math
# =============================================================================

def _spearman_ic(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation. Plain numpy implementation to avoid a
    scipy dependency. Returns 0.0 when either side has zero rank-variance."""
    if a.size < 2:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean(); rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    if denom == 0.0:
        return 0.0
    return float((ra * rb).sum() / denom)


def compute_vol_baseline(targets: np.ndarray, h_weights: np.ndarray) -> VolBaseline:
    """Predict-mean baseline = constant per-horizon = mean of target.
    The MSE under that baseline equals the variance of target per horizon."""
    H = targets.shape[1]
    means = targets.mean(axis=0)
    per_h_mse = ((targets - means[None, :]) ** 2).mean(axis=0)
    weighted = float((per_h_mse * h_weights).sum())
    return VolBaseline(per_horizon_mse=[float(x) for x in per_h_mse],
                       weighted_mse=weighted)


def compute_vol_horizons(preds: np.ndarray, targets: np.ndarray) -> List[VolHorizonRow]:
    H = preds.shape[1]
    rows: List[VolHorizonRow] = []
    for h in range(H):
        ph = preds[:, h]
        th = targets[:, h]
        mae = float(np.abs(ph - th).mean())
        mean_p = float(ph.mean())
        mean_t = float(th.mean())
        ic = _spearman_ic(ph, th)
        # Median-split classifier accuracy.
        med_p = float(np.median(ph))
        med_t = float(np.median(th))
        binary = float(((ph > med_p) == (th > med_t)).mean())
        # Top-decile vol lift: mean (exp(true) - eps) on top-10% pred,
        # divided by mean (exp(true) - eps) over the population.
        thr = float(np.percentile(ph, 90))
        mask = ph >= thr
        # Use exp(target) ≈ |return|+eps as the realised vol scale.
        vol_pop = float(np.exp(th).mean())
        vol_top = float(np.exp(th[mask]).mean()) if mask.any() else float("nan")
        lift = vol_top / vol_pop if vol_pop > 0 else float("nan")
        rows.append(VolHorizonRow(
            horizon=h + 1, mae_log_vol=mae,
            mean_pred_log_vol=mean_p, mean_true_log_vol=mean_t,
            spearman_ic=ic,
            median_split_accuracy=binary,
            top_decile_vol_lift=lift,
        ))
    return rows


def compute_vol_calibration(preds: np.ndarray, targets: np.ndarray,
                            horizons: Sequence[int],
                            n_deciles: int) -> List[VolCalibrationCell]:
    """For each requested horizon, sort samples by predicted log-vol, bin
    into n_deciles equal-count buckets, and report the mean predicted and
    mean realised log-vol per bucket. Monotonicity is the signal."""
    out: List[VolCalibrationCell] = []
    qs = np.linspace(0, 100, n_deciles + 1)
    for h in horizons:
        ph = preds[:, h - 1]
        th = targets[:, h - 1]
        edges = np.percentile(ph, qs)
        for d in range(n_deciles):
            lo, hi = edges[d], edges[d + 1]
            if d == n_deciles - 1:
                mask = (ph >= lo) & (ph <= hi)
            else:
                mask = (ph >= lo) & (ph < hi)
            n = int(mask.sum())
            if n == 0:
                out.append(VolCalibrationCell(
                    horizon=h, decile=d + 1,
                    mean_pred_log_vol=float("nan"),
                    mean_true_log_vol=float("nan"),
                    n=0,
                ))
                continue
            out.append(VolCalibrationCell(
                horizon=h, decile=d + 1,
                mean_pred_log_vol=float(ph[mask].mean()),
                mean_true_log_vol=float(th[mask].mean()),
                n=n,
            ))
    return out


# =============================================================================
# Build the full report  (dispatches on cfg.model.output_head.target_type)
# =============================================================================

def _build_directional_report(
    cfg, split, target_symbol, preds, targets, anchors,
    horizon_weights_np, test_hours,
) -> TradeabilityReport:
    cfg_an = cfg.section("test").section("analysis")
    horizons = list(cfg_an.req("horizons_to_analyze"))
    quantiles = list(cfg_an.req("magnitude_quantiles"))
    cost_pip = float(cfg_an.req("cost_pip"))
    horizon_overlap_correction = bool(cfg_an.req("horizon_overlap_correction"))
    sig_z = float(cfg_an.req("significance_z"))

    median_anchor = float(np.median(anchors)) if anchors.size else 1.0
    cost_log = (cost_pip * 1e-4) / max(median_anchor, 1e-12)

    baseline = compute_baseline(targets, horizon_weights_np)
    stratified = compute_stratified(preds, targets, quantiles=quantiles)
    cells = compute_backtest_cells(
        preds, targets, horizons, quantiles,
        cost_log=cost_log, test_hours=test_hours,
        horizon_overlap_correction=horizon_overlap_correction, sig_z=sig_z,
    )
    positive_cells = [c for c in cells if c.pnl_year_pct > 0]
    best = max(cells, key=lambda c: c.pnl_year_pct, default=None)
    return TradeabilityReport(
        split=split, target_symbol=target_symbol,
        cost_pip=cost_pip, cost_log=cost_log,
        test_hours=test_hours,
        horizon_overlap_correction=horizon_overlap_correction,
        baseline=baseline, stratified=stratified,
        backtest_cells=cells,
        best_cell=best,
        n_positive_cells=len(positive_cells),
    )


def _build_vol_report(
    cfg, split, target_symbol, preds, targets, horizon_weights_np, test_hours,
) -> "VolReport":
    cfg_an = cfg.section("test").section("analysis")
    cfg_vol = cfg_an.section("vol")
    n_deciles = int(cfg_vol.req("calibration_deciles"))
    ic_thr = float(cfg_vol.req("ic_significant_threshold"))
    horizons = list(cfg_an.req("horizons_to_analyze"))

    baseline = compute_vol_baseline(targets, horizon_weights_np)
    horizon_rows = compute_vol_horizons(preds, targets)
    calibration = compute_vol_calibration(preds, targets, horizons, n_deciles)
    best = max(horizon_rows, key=lambda r: r.spearman_ic, default=None)
    n_signal = sum(1 for r in horizon_rows if r.spearman_ic > ic_thr)
    return VolReport(
        split=split, target_symbol=target_symbol,
        test_hours=test_hours, eps=1e-9,
        baseline=baseline, horizons=horizon_rows,
        calibration=calibration, best_horizon=best,
        ic_significant_threshold=ic_thr,
        n_horizons_with_signal=n_signal,
    )


def build_report(
    cfg,
    split: str,
    target_symbol: Optional[str],
    preds: np.ndarray,
    targets: np.ndarray,
    anchors: np.ndarray,
    horizon_weights_np: np.ndarray,
    test_hours: float,
):
    """Return TradeabilityReport (directional mode) or VolReport (vol mode).
    Mode is read from cfg.model.output_head.target_type."""
    cfg_an = cfg.section("test").section("analysis")
    if not bool(cfg_an.req("enabled")):
        return None
    target_type = str(cfg.section("model").section("output_head").req("target_type"))
    if target_type == "log_abs_return":
        return _build_vol_report(cfg, split, target_symbol, preds, targets,
                                 horizon_weights_np, test_hours)
    return _build_directional_report(
        cfg, split, target_symbol, preds, targets, anchors,
        horizon_weights_np, test_hours,
    )


# =============================================================================
# Pretty rendering
# =============================================================================

def render_panels(rep, weighted_loss: float) -> Group:
    if rep is None:
        return Group(Text("(tradeability analysis disabled)", style="grey50"))
    if isinstance(rep, VolReport):
        return _render_vol_panels(rep, weighted_loss)

    # Baseline summary
    base_t = Table.grid(padding=(0, 2))
    base_t.add_column(style="bold white", justify="right")
    base_t.add_column(style="cyan")
    above = "ABOVE baseline (no signal beyond predict-zero)"
    below = "BELOW baseline (real signal extracted)"
    delta = weighted_loss - rep.baseline.weighted
    delta_pct = (1.0 - weighted_loss / rep.baseline.weighted) * 100.0 \
        if rep.baseline.weighted > 0 else 0.0
    judge = below if weighted_loss < rep.baseline.weighted else above
    base_t.add_row("predict-zero baseline (weighted MSE)", f"{rep.baseline.weighted:.6f}")
    base_t.add_row("model     weighted loss", f"{weighted_loss:.6f}")
    base_t.add_row("→ verdict", f"{judge}  (Δ = {delta:+.6f},  {delta_pct:+.2f}% vs baseline)")
    base_t.add_row("avg |move| h=1 (target)", f"{rep.baseline.avg_abs_move_h1_pct:.4f}%")
    base_t.add_row("avg |move| h=24 (target)", f"{rep.baseline.avg_abs_move_h24_pct:.4f}%")
    base_t.add_row("trading cost assumption", f"{rep.cost_pip:.2f} pip = {rep.cost_log*100:.4f}%")
    base_panel = Panel(base_t, title="baseline & costs", border_style="cyan", padding=(0, 1))

    # Stratified table
    strat_t = Table(show_header=True, header_style="bold magenta", border_style="grey50", expand=True)
    for c in ("h", "all", "top 50%", "top 30%", "top 10%", "top 5%"):
        strat_t.add_column(c, justify="right")
    for r in rep.stratified:
        strat_t.add_row(
            f"{r.horizon}", f"{r.dir_acc_all*100:.2f}%",
            f"{r.dir_acc_top50*100:.2f}%", f"{r.dir_acc_top30*100:.2f}%",
            f"{r.dir_acc_top10*100:.2f}%", f"{r.dir_acc_top5*100:.2f}%",
        )
    strat_panel = Panel(strat_t, title="dir.acc % stratified by |pred| magnitude (per horizon)",
                        border_style="grey50", padding=(0, 1))

    # Backtest cells (best 12 by P&L)
    bt_t = Table(show_header=True, header_style="bold magenta", border_style="grey50", expand=True)
    for c in ("h", "qtile", "n_sig", "dir%", "CI ±", "edge%", "tr/yr", "P&L%/yr"):
        bt_t.add_column(c, justify="right")
    sorted_cells = sorted(rep.backtest_cells, key=lambda c: c.pnl_year_pct, reverse=True)[:12]
    for c in sorted_cells:
        ci_half = (c.dir_acc_ci_hi - c.dir_acc_ci_lo) / 2.0
        bt_t.add_row(
            f"{c.horizon}", f"{c.quantile}",
            f"{c.n_signals:,}", f"{c.dir_acc*100:.2f}%",
            f"{ci_half:.2f}",
            f"{c.edge_per_trade*100:+.4f}%",
            f"{c.trades_per_year:.0f}",
            f"{c.pnl_year_pct:+.2f}%",
        )
    bt_panel = Panel(bt_t,
                     title=f"backtest cells (top 12 of {len(rep.backtest_cells)} tested, "
                           f"{rep.n_positive_cells} positive)",
                     border_style="grey50", padding=(0, 1))

    # Best cell highlight
    if rep.best_cell:
        c = rep.best_cell
        verdict = "actionable signal" if (c.dir_acc_ci_lo > 50.0) else \
                  ("borderline (CI includes random)" if c.pnl_year_pct > 0 else "no signal")
        best_text = Text()
        best_text.append("BEST ", style="bold yellow"); best_text.append("cell:  ")
        best_text.append(f"h={c.horizon}  q={c.quantile}  thr={c.threshold:.5f}  n={c.n_signals:,}\n",
                         style="white")
        best_text.append(f"  dir.acc = ", style="grey70")
        best_text.append(f"{c.dir_acc*100:.2f}% ", style="bold cyan")
        best_text.append(f"(95% CI [{c.dir_acc_ci_lo:.2f}%, {c.dir_acc_ci_hi:.2f}%])\n", style="grey70")
        best_text.append(f"  edge per trade = {c.edge_per_trade*100:+.4f}%   "
                         f"P&L/year = ", style="grey70")
        best_text.append(f"{c.pnl_year_pct:+.2f}%", style="bold yellow")
        best_text.append(f"  (5x leverage = {c.pnl_year_pct*5:+.2f}%/yr)\n", style="grey70")
        best_text.append(f"  → verdict: {verdict}",
                         style="bold green" if (c.dir_acc_ci_lo > 50.0) else "bold yellow")
        best_panel = Panel(best_text, title="best cell", border_style="yellow", padding=(0, 1))
    else:
        best_panel = Panel(Text("(no cell met n>=30)"), title="best cell",
                          border_style="yellow", padding=(0, 1))

    return Group(base_panel, strat_panel, bt_panel, best_panel)


def format_markdown_section(rep, weighted_loss: float) -> str:
    if rep is None:
        return ""
    if isinstance(rep, VolReport):
        return _format_vol_markdown_section(rep, weighted_loss)
    lines: List[str] = []
    lines.append("\n## Tradeability analysis")
    lines.append("")
    lines.append(f"- target symbol: **{rep.target_symbol or 'multi-asset'}**")
    lines.append(f"- predict-zero baseline (weighted MSE): **{rep.baseline.weighted:.6f}**")
    lines.append(f"- model weighted loss: **{weighted_loss:.6f}**")
    delta_pct = (1.0 - weighted_loss / rep.baseline.weighted) * 100.0 if rep.baseline.weighted > 0 else 0.0
    lines.append(f"- delta vs baseline: {delta_pct:+.2f}% ({'BELOW' if weighted_loss < rep.baseline.weighted else 'ABOVE'} = "
                 f"{'real signal' if weighted_loss < rep.baseline.weighted else 'no signal'})")
    lines.append(f"- avg |move|: h=1 {rep.baseline.avg_abs_move_h1_pct:.4f}%, "
                 f"h=24 {rep.baseline.avg_abs_move_h24_pct:.4f}%")
    lines.append(f"- assumed round-trip cost: **{rep.cost_pip:.2f} pip** = {rep.cost_log*100:.4f}% in log-return units")
    lines.append(f"- horizon-overlap correction: {rep.horizon_overlap_correction}")
    lines.append("")

    lines.append("### Per-horizon dir.acc stratified by |pred| magnitude")
    lines.append("")
    lines.append("| h | all | top 50% | top 30% | top 10% | top 5% |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for r in rep.stratified:
        lines.append(f"| {r.horizon} | {r.dir_acc_all*100:.2f}% | {r.dir_acc_top50*100:.2f}% | "
                     f"{r.dir_acc_top30*100:.2f}% | {r.dir_acc_top10*100:.2f}% | "
                     f"{r.dir_acc_top5*100:.2f}% |")
    lines.append("")

    lines.append(f"### Backtest cells ({len(rep.backtest_cells)} tested, {rep.n_positive_cells} positive)")
    lines.append("")
    lines.append("Top 20 by est. annual P&L:")
    lines.append("")
    lines.append("| h | qtile | thr | n | dir% | 95%CI | edge% | tr/yr | P&L%/yr |")
    lines.append("|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    sorted_cells = sorted(rep.backtest_cells, key=lambda c: c.pnl_year_pct, reverse=True)[:20]
    for c in sorted_cells:
        lines.append(f"| {c.horizon} | {c.quantile} | {c.threshold:.5f} | {c.n_signals:,} | "
                     f"{c.dir_acc*100:.2f}% | [{c.dir_acc_ci_lo:.2f},{c.dir_acc_ci_hi:.2f}] | "
                     f"{c.edge_per_trade*100:+.4f}% | {c.trades_per_year:.0f} | "
                     f"{c.pnl_year_pct:+.2f}% |")
    lines.append("")

    if rep.best_cell:
        c = rep.best_cell
        verdict = ("**actionable signal**" if c.dir_acc_ci_lo > 50.0 else
                   "borderline (CI includes random)" if c.pnl_year_pct > 0 else
                   "no signal")
        lines.append("### BEST cell")
        lines.append("")
        lines.append(f"- h={c.horizon}, qtile={c.quantile} (top {100-c.quantile}%), "
                     f"thr={c.threshold:.5f}, n={c.n_signals:,}")
        lines.append(f"- dir.acc = **{c.dir_acc*100:.2f}%** "
                     f"(95% CI [{c.dir_acc_ci_lo:.2f}%, {c.dir_acc_ci_hi:.2f}%])")
        lines.append(f"- edge per trade (after cost) = {c.edge_per_trade*100:+.4f}%")
        lines.append(f"- est. annual P&L = **{c.pnl_year_pct:+.2f}%** "
                     f"(5x leverage = {c.pnl_year_pct*5:+.2f}%)")
        lines.append(f"- verdict: {verdict}")
    return "\n".join(lines)


# =============================================================================
# Vol-mode renderers (panels for TUI + markdown section)
# =============================================================================

def _render_vol_panels(rep: "VolReport", weighted_loss: float) -> Group:
    # Baseline summary
    base_t = Table.grid(padding=(0, 2))
    base_t.add_column(style="bold white", justify="right")
    base_t.add_column(style="cyan")
    delta_pct = (1.0 - weighted_loss / rep.baseline.weighted_mse) * 100.0 \
        if rep.baseline.weighted_mse > 0 else 0.0
    judge = ("BELOW baseline (real signal extracted)" if weighted_loss < rep.baseline.weighted_mse
             else "ABOVE baseline (no signal beyond predict-mean)")
    base_t.add_row("predict-mean baseline (weighted MSE)", f"{rep.baseline.weighted_mse:.6f}")
    base_t.add_row("model     weighted loss",              f"{weighted_loss:.6f}")
    base_t.add_row("→ verdict", f"{judge}  ({delta_pct:+.2f}% vs baseline)")
    base_t.add_row("horizons with IC > thr", f"{rep.n_horizons_with_signal}/{len(rep.horizons)}  "
                                              f"(thr={rep.ic_significant_threshold:.3f})")
    base_panel = Panel(base_t, title="vol baseline & headline",
                       border_style="cyan", padding=(0, 1))

    # Per-horizon table
    h_t = Table(show_header=True, header_style="bold magenta",
                border_style="grey50", expand=True)
    for c in ("h", "MAE log-vol", "mean pred", "mean true", "Spearman IC",
              "med-split acc", "top-10% lift"):
        h_t.add_column(c, justify="right")
    for r in rep.horizons:
        ic_style = "[bold green]" if r.spearman_ic > rep.ic_significant_threshold else ""
        ic_close = "[/bold green]" if ic_style else ""
        h_t.add_row(
            f"{r.horizon}", f"{r.mae_log_vol:.4f}",
            f"{r.mean_pred_log_vol:+.3f}", f"{r.mean_true_log_vol:+.3f}",
            f"{ic_style}{r.spearman_ic:+.4f}{ic_close}",
            f"{r.median_split_accuracy*100:.2f}%",
            f"{r.top_decile_vol_lift:.3f}x",
        )
    h_panel = Panel(h_t, title="per-horizon vol metrics",
                    border_style="grey50", padding=(0, 1))

    # Best horizon highlight
    if rep.best_horizon:
        r = rep.best_horizon
        verdict = ("actionable signal" if r.spearman_ic > rep.ic_significant_threshold
                   else "no significant signal at any horizon")
        b_text = Text()
        b_text.append("BEST ", style="bold yellow"); b_text.append("horizon (by IC):  ")
        b_text.append(f"h={r.horizon}\n", style="white")
        b_text.append(f"  Spearman IC      = ", style="grey70")
        b_text.append(f"{r.spearman_ic:+.4f}\n", style="bold cyan")
        b_text.append(f"  median-split acc = {r.median_split_accuracy*100:.2f}%\n", style="grey70")
        b_text.append(f"  top-10% vol lift = {r.top_decile_vol_lift:.3f}x  "
                      f"(realised vol on top-10%-pred / pop. mean)\n", style="grey70")
        b_text.append(f"  → verdict: {verdict}",
                      style="bold green" if r.spearman_ic > rep.ic_significant_threshold
                      else "bold yellow")
        best_panel = Panel(b_text, title="best horizon",
                           border_style="yellow", padding=(0, 1))
    else:
        best_panel = Panel(Text("(no horizons evaluated)"),
                           title="best horizon",
                           border_style="yellow", padding=(0, 1))

    return Group(base_panel, h_panel, best_panel)


def _format_vol_markdown_section(rep: "VolReport", weighted_loss: float) -> str:
    L: List[str] = []
    L.append("\n## Vol analysis  (target_type = log_abs_return)")
    L.append("")
    L.append(f"- target symbol: **{rep.target_symbol or 'multi-asset'}**")
    L.append(f"- predict-mean baseline (weighted MSE): **{rep.baseline.weighted_mse:.6f}**")
    L.append(f"- model weighted loss: **{weighted_loss:.6f}**")
    delta_pct = (1.0 - weighted_loss / rep.baseline.weighted_mse) * 100.0 \
        if rep.baseline.weighted_mse > 0 else 0.0
    L.append(f"- delta vs baseline: {delta_pct:+.2f}% "
             f"({'BELOW' if weighted_loss < rep.baseline.weighted_mse else 'ABOVE'} = "
             f"{'real signal' if weighted_loss < rep.baseline.weighted_mse else 'no signal'})")
    L.append(f"- horizons with IC > {rep.ic_significant_threshold:.3f}: "
             f"**{rep.n_horizons_with_signal} / {len(rep.horizons)}**")
    L.append(f"- target = log(|signed log_return| + {rep.eps:.0e})")
    L.append("")

    L.append("### Per-horizon vol metrics")
    L.append("")
    L.append("| h | MAE log-vol | mean pred | mean true | Spearman IC | "
             "med-split acc | top-10% lift |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|")
    for r in rep.horizons:
        L.append(f"| {r.horizon} | {r.mae_log_vol:.4f} | "
                 f"{r.mean_pred_log_vol:+.3f} | {r.mean_true_log_vol:+.3f} | "
                 f"{r.spearman_ic:+.4f} | "
                 f"{r.median_split_accuracy*100:.2f}% | "
                 f"{r.top_decile_vol_lift:.3f}x |")
    L.append("")

    if rep.calibration:
        # Group calibration cells by horizon for readability.
        L.append("### Calibration (per-horizon, by predicted-vol decile)")
        L.append("")
        from collections import defaultdict
        by_h: Dict[int, List[VolCalibrationCell]] = defaultdict(list)
        for c in rep.calibration:
            by_h[c.horizon].append(c)
        for h in sorted(by_h.keys()):
            L.append(f"**h={h}**")
            L.append("")
            L.append("| decile | mean pred log-vol | mean true log-vol | n |")
            L.append("|---:|---:|---:|---:|")
            for c in by_h[h]:
                if c.n == 0:
                    L.append(f"| {c.decile} | (empty) | (empty) | 0 |")
                else:
                    L.append(f"| {c.decile} | {c.mean_pred_log_vol:+.3f} | "
                             f"{c.mean_true_log_vol:+.3f} | {c.n:,} |")
            L.append("")

    if rep.best_horizon:
        r = rep.best_horizon
        verdict = ("**actionable signal**" if r.spearman_ic > rep.ic_significant_threshold
                   else "no significant signal at any horizon")
        L.append("### BEST horizon")
        L.append("")
        L.append(f"- h={r.horizon}")
        L.append(f"- Spearman IC = **{r.spearman_ic:+.4f}**")
        L.append(f"- median-split classifier accuracy = **{r.median_split_accuracy*100:.2f}%**")
        L.append(f"- top-10% vol lift = **{r.top_decile_vol_lift:.3f}x**")
        L.append(f"- verdict: {verdict}")
    return "\n".join(L)
