"""Convergence-study helpers shared by the analysis/ scripts (E8–E19).

  1. Counter, counted, convergence_study : run a rule, count f evaluations, collect errors
  2. fit_slope, fit_rate, first_below  : measured algebraic order / exponential rate / where rounding is hit
  3. plot_loglog, plot_semilogy, reference_slope, style_axes, savefig : figures

Readme.pdf §4: "Always plot error against the number of function evaluations".
Readme.pdf §7: "error versus h or N on log–log axes, with the measured slope next to the theoretical one".
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
## TYPE_CHECKING : matplotlib types are imported for the type checker only, so study still does not import matplotlib at run time

ROUNDING = 1e-14
## ROUNDING : 이보다 작은 오차는 반올림 수준으로 보고 기울기 계산에서 제외

STOP_ULPS = 10
## STOP_ULPS : convergence_study(stop_ulp=True) 의 중단 기준, |오차| <= STOP_ULPS * ulp(exact)
##             (E08 / E10 의 반올림 바닥은 0 ~ 5 ulp → 10 ulp 면 바닥은 잡고 아직 수렴 중인 점은 남김)

FIGURES = Path(__file__).resolve().parents[1] / "figures"
## FIGURES : 프로젝트 루트의 figures/ 폴더 (어디서 실행해도 같은 곳에 저장)


# --------------------------------------------------------------------------
# 1. Convergence study
# --------------------------------------------------------------------------
class Counter:
    """Callable wrapper that counts how many points f has been evaluated at."""
    # wraps a function f and counts at how many points f was evaluated.
    # a Counter object can be called like a function (__call__), so it can replace f directly.
    # e.g. fc = Counter(np.exp); trapezoid(fc, 0, 1, 100); fc.n -> 101

    def __init__(self, f: Callable) -> None:
        self.f = f
        self.n = 0

    def __call__(self, x: float | np.ndarray):  # returns the same as f(x)
        # runs when called as fc(x): evaluates f(x) and increases n by the number of elements of x.
        y = self.f(x)
        self.n += np.size(x)
        # np.size(x) : 1 for a scalar, number of elements for an array -> correct count for vectorised calls
        return y

    def reset(self) -> None:
        self.n = 0


def counted(rule: Callable, f: Callable, *args, **kw) -> tuple[float, int]:
    """Run rule(Counter(f), *args, **kw); return (value, number of f evaluations)."""
    ## 예: counted(simpson, np.exp, 0, 1, 10) -> (1.71828..., 11)
    fc = Counter(f)
    value = rule(fc, *args, **kw)
    return float(value), fc.n


def convergence_study(method: Callable, ns: Iterable, exact: float,
                      stop_ulp: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # method : n -> (float, int)
    """Call method(n) for every n in ns. Returns (N_evals, abs_err, values) as arrays.

    stop_ulp : stop as soon as |error| <= STOP_ULPS * ulp(exact); the remaining n are not computed
               (the returned arrays end at that n, which is included).
    """
    ## method : n -> (값, 호출 횟수). 보통 counted를 감싼 lambda
    ## ns     : 시험할 n 목록 (소구간 수, Gauss 점 수, Romberg 행 수 ...)
    ## exact  : 기준값 (정답 또는 훨씬 정밀한 계산값 — 보고서에 어느 쪽인지 명시)
    N, val = [], []
    for n in ns:
        v, ne = method(n)
        val.append(v)
        N.append(ne)
        if stop_ulp and abs(v - exact) <= STOP_ULPS * np.spacing(abs(exact)):
            break
            ## 오차가 반올림 바닥 (기준값의 10 ulp) 이하 → 더 큰 n 은 계산하지 않음
    N_arr, val_arr = np.asarray(N), np.asarray(val, dtype=float)
    return N_arr, np.abs(val_arr - exact), val_arr


# --------------------------------------------------------------------------
# 2. Measured rates
# --------------------------------------------------------------------------
def _usable(N, err, tail, floor) -> tuple[np.ndarray, np.ndarray]:
    ## 반올림 수준(err <= floor) 점을 버리고, tail이 있으면 뒤에서 tail개만 남긴다
    N, err = np.asarray(N, dtype=float), np.asarray(err, dtype=float)
    keep = np.isfinite(err) & (err > floor)
    N, err = N[keep], err[keep]
    if tail is not None:
        N, err = N[-tail:], err[-tail:]
    return N, err


def fit_slope(N: ArrayLike, err: ArrayLike, tail: int | None = None, floor: float = ROUNDING) -> float:
    """Algebraic order: least-squares slope p of log(err) vs log(N), err ~ C N^p.

    tail  : use only the last `tail` usable points (the asymptotic regime)
    floor : points with err <= floor (rounding level) are dropped
    Returns nan if fewer than 2 points remain.
    """
    ## log err = log C + p log N  -> 직선의 기울기 p (수렴하면 음수, 사다리꼴 -2, Simpson -4)
    N, err = _usable(N, err, tail, floor)
    if N.size < 2:
        return np.nan
    return float(np.polyfit(np.log(N), np.log(err), 1)[0])
    ## polyfit(..., 1)[0] : 1차식 a t + b 의 a


def fit_rate(N: ArrayLike, err: ArrayLike, tail: int | None = None, floor: float = ROUNDING) -> float:
    """Exponential rate: least-squares alpha in err ~ C exp(-alpha N), i.e. slope of log(err) vs N.

    Use for the periodic trapezoid rule (E10) and Gauss / Clenshaw–Curtis on smooth integrands.
    Returns alpha > 0 when converging; nan if fewer than 2 points remain.
    """
    ## log err = log C - alpha N  -> semilog 그래프에서 직선, 기울기 -alpha
    N, err = _usable(N, err, tail, floor)
    if N.size < 2:
        return np.nan
    return float(-np.polyfit(N, np.log(err), 1)[0])


def first_below(N: ArrayLike, err: ArrayLike, level: float = 1e-13) -> int | None:
    """Smallest N whose error is below `level` (None if never reached).

    For rules that converge so fast that a slope is meaningless (Gauss on a polynomial integrand).
    """
    N, err = np.asarray(N), np.asarray(err, dtype=float)
    hit = np.nonzero(err < level)[0]
    return int(N[hit[0]]) if hit.size else None


# --------------------------------------------------------------------------
# 3. Figures
# --------------------------------------------------------------------------
def _plot_errors(ax, N, err, label, note, fmt, **plot_kw) -> list[Line2D]:
    ## 공통 그리기: 오차가 0인 점(로그 축에 못 그림)은 빼고, note가 있으면 범례에 덧붙인다
    N, err = np.asarray(N, dtype=float), np.asarray(err, dtype=float)
    keep = err > 0
    if note:
        label = f"{label}  ({note})"
    return ax.plot(N[keep], err[keep], fmt, label=label, **plot_kw)


def plot_loglog(ax: Axes, N: ArrayLike, err: ArrayLike, label: str, slope: float | None = None,
                fmt: str = "o-", **plot_kw) -> list:
    """err vs N on log–log axes; the measured slope (if finite) goes into the legend."""
    ## 예: 범례 "trapezoid  (slope -1.51)"
    note = f"slope {slope:.2f}" if slope is not None and np.isfinite(slope) else None
    lines = _plot_errors(ax, N, err, label, note, fmt, **plot_kw)
    ax.set_xscale("log")
    ax.set_yscale("log")
    return lines


def plot_semilogy(ax: Axes, N: ArrayLike, err: ArrayLike, label: str, rate: float | None = None,
                  fmt: str = "o-", **plot_kw) -> list:
    """err vs N with a log y-axis only (exponential convergence is a straight line, E10)."""
    ## 예: 범례 "ellipse L  (rate 0.65)"  -> err ~ exp(-0.65 N)
    note = f"rate {rate:.2f}" if rate is not None and np.isfinite(rate) else None
    lines = _plot_errors(ax, N, err, label, note, fmt, **plot_kw)
    ax.set_yscale("log")
    return lines


def reference_slope(ax: Axes, N: ArrayLike, err0: float, p: float, label: str | None = None,
                    **plot_kw) -> list:
    """Dashed guide line err = err0 (N / N[0])^p, i.e. the theoretical order p through (N[0], err0)."""
    ## err0 : 안내선이 첫 N에서 지날 오차값 (보통 측정 곡선의 첫 점)
    N = np.asarray(N, dtype=float)
    kw: dict[str, Any] = dict(color="gray", linestyle="--", linewidth=1)
    kw.update(plot_kw)
    return ax.plot(N, err0 * (N / N[0]) ** p, label=label or f"$N^{{{p:g}}}$", **kw)
    ## f"$N^{{{p:g}}}$" -> "$N^{-2}$" ({{ }} 는 f-string 안의 글자 { })


def style_axes(ax: Axes, xlabel: str, ylabel: str, title: str | None = None, legend: bool = True) -> None:
    """Axis labels (with units, Readme §6), light grid on major and minor ticks, legend."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize="small")


def savefig(fig: Figure, name: str) -> Path:  # name e.g. "Figure_E08.pdf"
    """tight_layout, then save to <project>/figures/<name> (folder created if missing)."""
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / name
    fig.tight_layout()
    fig.savefig(path)
    print(f"saved {path.relative_to(FIGURES.parent)}")
    return path
