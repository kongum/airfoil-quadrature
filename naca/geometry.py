"""E6 — Geometry routines.

(a) graph form,  eqs. (4)–(6): area_graph, centroid_graph, second_moments_graph, perimeter_graph_s
(b) closed form, eq. (8)     : props_closed(curve, N)
(c) point data, eq. (9)      : props_polygon(X, Y)

The integration rule is a parameter: rule="trapezoid" | "simpson" | "romberg" |
"adaptive" | "gauss", or any callable rule(f, a, b, n).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import ArrayLike

from .quadrature import (trapezoid, simpson, romberg, adaptive_simpson,
                         gauss_legendre, gauss_nodes, substitute_s2)
from . import spline
# spline : module, so spline.CubicSpline is looked up when perimeter_spline is called

if TYPE_CHECKING:
    from .shapes import NACA4, Ellipse
# TYPE_CHECKING : shapes is imported for the type checker only (no new run-time import)

RULES = {
    "trapezoid": lambda f, a, b, n, tol: trapezoid(f, a, b, n),
    "simpson":   lambda f, a, b, n, tol: simpson(f, a, b, n),
    "romberg":   lambda f, a, b, n, tol: cast(float, romberg(f, a, b, n, tol=tol)),   # n = levels; cast: without return_table romberg returns the value only
    "adaptive":  lambda f, a, b, n, tol: adaptive_simpson(f, a, b, tol),  # n unused
    "gauss":     lambda f, a, b, n, tol: gauss_legendre(f, a, b, n),
}
# RULES : rule name (str) -> integration function. The rules take different arguments,
#         so each is wrapped in a lambda with the common signature (f, a, b, n, tol).
#   meaning of n : trapezoid/simpson = subintervals, romberg = levels, gauss = points, adaptive = unused (uses tol)


def integrate(g: Callable, a: float, b: float, rule: str | Callable = "simpson", n: int = 64,
              tol: float = 1e-10, subst: bool = False) -> float:
    """∫_a^b g dx with the chosen rule; subst=True applies x = s^2 first."""
    # rule  : rule name ("simpson", ...) or a function of the form rule(f, a, b, n)
    # subst : if True, apply the substitution x = s^2 first (removes the sqrt(x) singularity, E8)
    if subst:
        if a < 0:
            raise ValueError("substitution x = s^2 needs a >= 0")
        g, a, b = substitute_s2(g), np.sqrt(a), np.sqrt(b)
        # integrand becomes g(s^2)*2s and the interval [a, b] -> [sqrt(a), sqrt(b)]
    if callable(rule):
        return rule(g, a, b, n)
        # a function was passed directly: call it as is
    try:
        return RULES[rule](g, a, b, n, tol)
        # a name was passed: look it up in RULES and call it
    except KeyError:
        raise ValueError(f"unknown rule: {rule}") from None
        # unknown name -> clearer error (from None : hides the original KeyError)


# --------------------------------------------------------------------------
# (a) graph form — yu, yl are functions of x
# --------------------------------------------------------------------------
# **kw : options passed straight to integrate (rule, n, tol, subst)
def area_graph(yu: Callable, yl: Callable, a: float, b: float, **kw) -> float:
    return integrate(lambda x: yu(x) - yl(x), a, b, **kw)


def centroid_graph(yu: Callable, yl: Callable, a: float, b: float, **kw) -> tuple[float, float]:
    A = area_graph(yu, yl, a, b, **kw)
    xbar = integrate(lambda x: x * (yu(x) - yl(x)), a, b, **kw) / A
    ybar = integrate(lambda x: yu(x) ** 2 - yl(x) ** 2, a, b, **kw) / (2 * A)
    return xbar, ybar


def second_moments_graph(yu: Callable, yl: Callable, a: float, b: float, **kw) -> tuple[float, float]:
    """(Ix about the x-axis, Iy about the y-axis)."""
    Ix = integrate(lambda x: yu(x) ** 3 - yl(x) ** 3, a, b, **kw) / 3
    Iy = integrate(lambda x: x * x * (yu(x) - yl(x)), a, b, **kw)
    return Ix, Iy


def perimeter_graph_s(dyu_ds: Callable, dyl_ds: Callable, a: float, b: float, **kw) -> float:
    """Arc length after x = s^2.

    dyu_ds, dyl_ds are d/ds [y(s^2)]; the integrand is sqrt((2s)^2 + (dy/ds)^2), smooth in s.
    Do not pass subst=True here — the integral is already in s.
    """
   
    if kw.get("subst", False):
        raise ValueError("perimeter_graph_s is already in s (x = s^2); do not pass subst=True")
        # already an integral in s, so subst=True would substitute twice (x = s^4) -> ValueError
    if a < 0:
        raise ValueError("needs a >= 0")
    
    g = lambda s: np.sqrt(4 * s * s + dyu_ds(s) ** 2) + np.sqrt(4 * s * s + dyl_ds(s) ** 2)
    return integrate(g, np.sqrt(a), np.sqrt(b), **kw)


# --------------------------------------------------------------------------
# (b) closed curve — Green's theorem, eq. (8)
# --------------------------------------------------------------------------
def props_closed(curve: NACA4 | Ellipse, N: int, rule: str | Callable = "trapezoid",
                 breaks: Sequence | None = None, tol: float = 1e-10) -> dict:
    """Area, perimeter, centroid, second moments of a CCW closed curve.

    curve  : object with point(phi), d_point(phi), period (see shapes.py); phi = curve parameter
    N      : subintervals over one period; with `breaks`, subintervals per piece
    breaks : parameter values to split at (e.g. curve.corners, E10);
             each piece is then integrated with `rule` (no longer periodic on its own).
    Returns a dict with keys A, L, xbar, ybar, Ix, Iy, Iyc.
    """

    phi0, phi1 = curve.period
    # phi0, phi1 : parameter interval (usually 0, 2pi)

    def line_integral(h: Callable) -> float:  # h : x, y, dx, dy -> ndarray
        # inner function: computes the line integral of h(x, y, dx, dy) as a 1-D integral in phi.
        # dx, dy in h receive dx/dphi, dy/dphi, so  oint P dx = int P(x(phi), y(phi)) x'(phi) dphi
        g = lambda phi: h(*curve.point(phi), *curve.d_point(phi))
        # g : phi -> h(x(phi), y(phi), x'(phi), y'(phi))

        if breaks is None:
            return integrate(g, phi0, phi1, rule=rule, n=N, tol=tol)
            # no split: integrate the whole period at once
        pts = sorted({phi0, phi1, *[c for c in breaks if phi0 <= c <= phi1]})
        # pts : split points (interval ends + breaks inside it), duplicates removed with a set, then sorted
        return sum(integrate(g, lo, hi, rule=rule, n=N, tol=tol) for lo, hi in zip(pts[:-1], pts[1:]))
        # zip(pts[:-1], pts[1:]) : neighbouring pairs (lo, hi) -> sum of the piecewise integrals

    A = line_integral(lambda x, y, dx, dy: x * dy - y * dx) / 2
    # A : area = 1/2 oint (x dy - y dx)   (P = -y/2, Q = x/2)
    L = line_integral(lambda x, y, dx, dy: np.sqrt(dx * dx + dy * dy))
    # L : perimeter = int sqrt(x'^2 + y'^2) dphi
    xbar = line_integral(lambda x, y, dx, dy: x * x * dy) / (2 * A)
    # xbar : xbar = (1/A) iint x dA = (1/A) * 1/2 oint x^2 dy   (P = 0, Q = x^2/2)
    ybar = -line_integral(lambda x, y, dx, dy: y * y * dx) / (2 * A)
    # ybar : ybar = (1/A) iint y dA = (1/A) * (-1/2 oint y^2 dx)   (P = -y^2/2, Q = 0)
    Ix = -line_integral(lambda x, y, dx, dy: y ** 3 * dx) / 3
    # Ix : I_x = iint y^2 dA = -1/3 oint y^3 dx   (P = -y^3/3, Q = 0)
    Iy = line_integral(lambda x, y, dx, dy: x ** 3 * dy) / 3
    # Iy : I_y = iint x^2 dA = 1/3 oint x^3 dy   (P = 0, Q = x^3/3)
    return dict(A=A, L=L, xbar=xbar, ybar=ybar, Ix=Ix, Iy=Iy, Iyc=Iy - A * xbar ** 2)
    # Iyc : I_y about the centroidal axis (parallel-axis theorem I_y - A xbar^2)


# --------------------------------------------------------------------------
# (c) polygon / point data — shoelace, eq. (9)
# --------------------------------------------------------------------------
def props_polygon(X: np.ndarray, Y: np.ndarray) -> dict:
    """Same dict as props_closed, from a closed CCW polygon (last vertex not repeated).

    All formulas are exact for the polygon (Green's theorem on straight edges):
      A    = 1/2  sum cr_i,                         cr_i = x_i y_{i+1} - x_{i+1} y_i   (shoelace, eq. (9))
      xbar = 1/(6A)  sum (x_i + x_{i+1}) cr_i,      ybar = 1/(6A) sum (y_i + y_{i+1}) cr_i
      Ix   = 1/12 sum (y_i^2 + y_i y_{i+1} + y_{i+1}^2) cr_i
      Iy   = 1/12 sum (x_i^2 + x_i x_{i+1} + x_{i+1}^2) cr_i
      L    = sum |P_{i+1} - P_i|
    """
    # X, Y : output of NACA4.polygon() / Ellipse.polygon() (last vertex does not repeat the first)
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    if X.shape != Y.shape or X.ndim != 1 or X.size < 3:
        raise ValueError("X, Y must be 1-D arrays of the same length >= 3")
    X1, Y1 = np.roll(X, -1), np.roll(Y, -1)
    # X1, Y1 : next vertex (x_{i+1}, y_{i+1}); roll closes the polygon (the last edge returns to vertex 0)
    cr = X * Y1 - X1 * Y
    # cr : cross product of consecutive vertices = twice the signed area of triangle (0, P_i, P_{i+1})
    A = cr.sum() / 2
    # A : shoelace area, eq. (9) (negative if the polygon is clockwise)
    xbar = ((X + X1) * cr).sum() / (6 * A)
    ybar = ((Y + Y1) * cr).sum() / (6 * A)
    # xbar, ybar : centroid, sum of triangle centroids weighted by their signed areas
    Ix = ((Y * Y + Y * Y1 + Y1 * Y1) * cr).sum() / 12
    Iy = ((X * X + X * X1 + X1 * X1) * cr).sum() / 12
    # Ix, Iy : -1/3 oint y^3 dx and 1/3 oint x^3 dy integrated exactly along each straight edge
    L = np.hypot(X1 - X, Y1 - Y).sum()
    # L : perimeter = sum of edge lengths
    return dict(A=A, L=L, xbar=xbar, ybar=ybar, Ix=Ix, Iy=Iy, Iyc=Iy - A * xbar ** 2)
    # Iyc : I_y about the centroidal axis (parallel-axis theorem), same keys as props_closed


# --------------------------------------------------------------------------
# (d) point data — arc length of the interpolating spline (E11, E12)
# --------------------------------------------------------------------------
def perimeter_spline(X: ArrayLike, Y: ArrayLike, bc: str | tuple = "not-a-knot", n_gauss: int = 5) -> float:
    """Arc length of the OPEN curve through the points (X, Y), via parametric cubic splines.

    The parameter is the cumulative chord length t (polygon length up to each point), so the
    curve may turn back (the nose) and need not be a graph y(x). X(t), Y(t) are interpolated by
    CubicSpline; their derivatives are analytic, and  L = ∫ sqrt(X'(t)^2 + Y'(t)^2) dt  is
    integrated piece by piece with n_gauss-point Gauss–Legendre (the integrand is smooth on each piece).
    integrate(rule="gauss") covers one interval only; the pieces have different lengths, so the
    nodes from gauss_nodes are mapped to every piece at once instead of calling integrate per piece.
    For a closed outline, call it once per surface and add.
    """
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    t = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(X), np.diff(Y)))])
    # t : cumulative chord length, strictly increasing if consecutive points differ
    sx, sy = spline.CubicSpline(t, X, bc), spline.CubicSpline(t, Y, bc)
    xg, wg = gauss_nodes(n_gauss)
    lo, hi = t[:-1], t[1:]
    tt = (hi - lo)[:, None] / 2 * xg + (hi + lo)[:, None] / 2
    # tt[i, k] : k-th Gauss node mapped to piece [t_i, t_{i+1}]  (all pieces at once, no Python loop)
    speed = np.hypot(sx.derivative(tt.ravel()), sy.derivative(tt.ravel())).reshape(tt.shape)
    return float(np.sum((hi - lo) / 2 * (speed @ wg)))
    # sum over pieces of (h_i / 2) * sum_k w_k * speed(t_ik)
