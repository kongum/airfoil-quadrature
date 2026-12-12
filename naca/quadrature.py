from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

# --------------------------------------------------------------------------
# Infrastructure
# --------------------------------------------------------------------------
def _eval(f: Callable, x: float | np.ndarray) -> np.ndarray:  # result dtype float
    """Evaluate f on an array in one call; f must be a numpy expression (or a constant)."""
    # note : f must be a numpy expression (np.sin, not math.sin). Three cases by the result shape.
    x = np.asarray(x, dtype=float)
    y = np.asarray(f(x), dtype=float)

    if y.ndim == 0:
        return np.full(x.shape, float(y))
        # constant function (e.g. lambda x: 1.0): one number even for array input -> fill to the shape of x
    elif y.shape == x.shape:
        return y
        # usual numpy expression: array of the same shape as x -> use as is
    else:
        raise ValueError(f"f returned shape {y.shape}, expected {x.shape}")
        # shape mismatch means f is written wrong -> raise immediately


def function_to_table(f: Callable, a: float, b: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample f at n + 1 equally spaced nodes on [a, b]."""

    if not callable(f):
        raise TypeError("f must be callable")
    if n < 1:
        raise ValueError("n must be >= 1")
    x = a + (b - a) / n * np.arange(n + 1)
    return x, _eval(f, x)
    # returns : (node array, function value array)


def substitute_s2(g: Callable) -> Callable:
    """∫_a^b g(x) dx = ∫_{√a}^{√b} g(s²)·2s ds.  Use with a -> sqrt(a), b -> sqrt(b)."""
    # note: the interval must also be changed [a, b] -> [sqrt(a), sqrt(b)] when calling.
    return lambda s: g(s * s) * 2 * s


def _check_table(xi: ArrayLike, fi: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    xi = np.asarray(xi, dtype=float)
    fi = np.asarray(fi, dtype=float)

    if xi.shape != fi.shape or xi.size < 2:
        raise ValueError("xi and fi must have the same length >= 2")
    order = np.argsort(xi)

    return xi[order], fi[order] # Fancy Indexing


# --------------------------------------------------------------------------
# Data form
# --------------------------------------------------------------------------
def trapezoid_data(xi: ArrayLike, fi: ArrayLike) -> float:
    xi, fi = _check_table(xi, fi)
    return float(np.sum(np.diff(xi) * (fi[:-1] + fi[1:]) / 2))


def simpson_data(xi: ArrayLike, fi: ArrayLike) -> float:  # xi : any spacing, length >= 3
    """Composite Simpson on data with arbitrary (non-uniform) spacing and any number of points >= 3.

    Each panel [x0, x2] uses the 3-point rule exact for quadratics with
    h0 = x1 - x0, h1 = x2 - x1 (reduces to h/3 (f0 + 4 f1 + f2) when h0 = h1).
    Even number of points (odd number of intervals): Simpson on the first n - 1 points, and the
    last interval [x_{n-2}, x_{n-1}] gets the exact integral of the quadratic through the last
    three points (local error O(h^4), so the global order is kept).
    """

    xi, fi = _check_table(xi, fi)
    if xi.size < 3:
        raise ValueError("Simpson needs at least 3 points")
    if np.any(np.diff(xi) == 0):
        raise ValueError("xi must not contain repeated nodes")

    m = xi.size if xi.size % 2 == 1 else xi.size - 1
    ## m : Simpson 패널에 쓰는 점 개수 (홀수)
    h0 = xi[1:m-1:2] - xi[0:m-2:2]
    h1 = xi[2:m:2] - xi[1:m-1:2]
    f0, f1, f2 = fi[0:m-2:2], fi[1:m-1:2], fi[2:m:2]
    H = h0 + h1
    total = np.sum(H / 6 * ((2 - h1 / h0) * f0 + H * H / (h0 * h1) * f1 + (2 - h0 / h1) * f2))

    if m < xi.size:
        h0, h1 = xi[-2] - xi[-3], xi[-1] - xi[-2]
        ## 마지막 구간 [x_{n-2}, x_{n-1}] : 마지막 세 점을 지나는 2차식의 정확한 적분
        total += (h1 * (2 * h1 + 3 * h0) / (6 * (h0 + h1)) * fi[-1]
                  + h1 * (h1 + 3 * h0) / (6 * h0) * fi[-2]
                  - h1 ** 3 / (6 * h0 * (h0 + h1)) * fi[-3])

    return float(total)


# --------------------------------------------------------------------------
# Callable form
# --------------------------------------------------------------------------
def trapezoid(f: Callable, a: float, b: float, n: int) -> float:
    """Composite trapezoid, n subintervals (n + 1 evaluations)."""
    return trapezoid_data(*function_to_table(f, a, b, n))


def simpson(f: Callable, a: float, b: float, n: int) -> float:  # n even
    """Composite Simpson, n subintervals (n even, n + 1 evaluations)."""
    if n % 2:
        raise ValueError("n must be even for Simpson")
    return simpson_data(*function_to_table(f, a, b, n))


def romberg(f: Callable, a: float, b: float, levels: int, tol: float | None = None,
            return_table: bool = False) -> float | tuple[float, np.ndarray]:
    """Romberg integration with `levels` rows (2**(levels-1) + 1 evaluations).

    tol=None runs all levels (use this for convergence studies);"""
    
    h = b - a
    R = np.zeros((levels + 1, levels + 1))
    R[1, 1] = h * (f(a) + f(b)) / 2
    last = 1
    # last : index of the last row actually computed (recorded because tol can stop early)

    for i in range(2, levels + 1):
        h = h / 2
        mid = a + (2 * np.arange(1, 2 ** (i - 2) + 1) - 1) * h
        R[i, 1] = R[i - 1, 1] / 2 + h * np.sum(_eval(f, mid))
        for j in range(2, i + 1):
            R[i, j] = R[i, j - 1] + (R[i, j - 1] - R[i - 1, j - 1]) / (4 ** (j - 1) - 1)
        last = i
        if tol is not None and i >= 4 and abs(R[i, i] - R[i - 1, i - 1]) < tol:
            break

    value = float(R[last, last])

    return (value, R[: last + 1, : last + 1]) if return_table else value

def adaptive_simpson(f: Callable, a: float, b: float, tol: float, max_depth: int = 50,
                     record: list | None = None) -> float:
    """Adaptive Simpson.

    record : optional list; every node where f is evaluated is appended (E9 node plot).
    """
    # tol       : target tolerance (halved when going down to the subintervals)
    # record    : if a list is given, every x where f is evaluated is appended (for the E9 node plot)

    def ev(x: float) -> float:
        # inner function: evaluates f(x) and records x if record is given
        if record is not None:
            record.append(x)
        return f(x)

    def recurse(a: float, b: float, fa: float, fm: float, fb: float, s: float, tol: float,
                depth: int) -> float:
        m = (a + b) / 2
        l, r = (a + m) / 2, (m + b) / 2
        fl, fr = ev(l), ev(r)
        sl = (m - a) * (fa + 4 * fl + fm) / 6
        sr = (b - m) * (fm + 4 * fr + fb) / 6
        
        if depth >= max_depth or abs(sl + sr - s) < 10 * tol:
            return sl + sr
        
        return (recurse(a, m, fa, fl, fm, sl, tol / 2, depth + 1)
                + recurse(m, b, fm, fr, fb, sr, tol / 2, depth + 1))

    fa, fm, fb = ev(a), ev((a + b) / 2), ev(b)
    s = (b - a) * (fa + 4 * fm + fb) / 6

    return float(recurse(a, b, fa, fm, fb, s, tol, 0))


def _legendre(n: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p_prev, p = np.ones_like(x), x.copy()
    
    for k in range(1, n):
        p_prev, p = p, ((2 * k + 1) * x * p - k * p_prev) / (k + 1)

    dp = n * (x * p - p_prev) / (x * x - 1)
    return p, dp


def gauss_nodes(n: int) -> tuple[np.ndarray, np.ndarray]:
    """n-point Gauss–Legendre nodes and weights on [-1, 1], nodes in ascending order.

    Nodes are the roots of P_n, found by Newton's method from x_k = cos(pi (k - 1/4) / (n + 1/2));
    weights w_k = 2 / ((1 - x_k^2) P_n'(x_k)^2).
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    k = np.arange(1, n + 1)
    x = np.cos(np.pi * (k - 0.25) / (n + 0.5))
    for _ in range(100):
        p, dp = _legendre(n, x)
        step = p / dp
        x = x - step
        if np.max(np.abs(step)) < 1e-15:
            break
    _, dp = _legendre(n, x)
    w = 2 / ((1 - x * x) * dp * dp)
    x, w = x[::-1], w[::-1]
    return x, w


def gauss_legendre(f: Callable, a: float, b: float, n: int) -> float:
    """n-point Gauss–Legendre on [a, b] (n evaluations)."""
    x, w = gauss_nodes(n)
    return float((b - a) / 2 * np.sum(w * _eval(f, (b - a) / 2 * x + (a + b) / 2)))
