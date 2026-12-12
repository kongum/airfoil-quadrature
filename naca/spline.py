"""E5 — Cubic spline and spline quadrature (team implementation).

On [x_i, x_{i+1}] the spline is  a_i + b_i (x-x_i) + c_i (x-x_i)^2 + d_i (x-x_i)^3,
whose integral is  h a + h^2 b / 2 + h^3 c / 3 + h^4 d / 4  (README §4).

The unknowns are c_0 .. c_n (c_i = S''(x_i) / 2). Continuity of S, S', S'' gives, for i = 1 .. n-1,

    h_{i-1} c_{i-1} + 2 (h_{i-1} + h_i) c_i + h_i c_{i+1} = r_i,   r_i = 3 (D_i - D_{i-1}),  D_i = (y_{i+1} - y_i) / h_i

plus two end conditions. The system is tridiagonal and solved by our own Thomas algorithm
(Readme §8: linear solvers are own code). Then
    a_i = y_i,   b_i = D_i - h_i (2 c_i + c_{i+1}) / 3,   d_i = (c_{i+1} - c_i) / (3 h_i).

Used by: E5 (spline quadrature), E11 (spline area / arc length), E12 (spline derivative of noisy data).
"""
import numpy as np


def solve_tridiagonal(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Thomas algorithm for a tridiagonal system (no pivoting: use on diagonally dominant systems).

    lower[i] multiplies x[i-1] in row i (lower[0] unused), upper[i] multiplies x[i+1] (upper[-1] unused).
    """
    n = diag.size
    c = np.zeros(n)
    d = np.zeros(n)
    # c, d : modified upper diagonal and right-hand side after forward elimination
    c[0] = upper[0] / diag[0] if n > 1 else 0.0
    d[0] = rhs[0] / diag[0]
    for i in range(1, n):
        m = diag[i] - lower[i] * c[i - 1]
        # m : pivot of row i after eliminating x[i-1]
        c[i] = upper[i] / m if i < n - 1 else 0.0
        d[i] = (rhs[i] - lower[i] * d[i - 1]) / m
    x = np.zeros(n)
    x[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
        # back substitution
    return x


class CubicSpline:
    def __init__(self, x, y, bc="natural"):
        """bc: "natural" | "not-a-knot" | ("clamped", dy0, dyn)

        natural    : S''(x_0) = S''(x_n) = 0                    (c_0 = c_n = 0)
        not-a-knot : S''' continuous at x_1 and x_{n-1}          (needs at least 4 points)
        clamped    : S'(x_0) = dy0, S'(x_n) = dyn
        """
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.bc = bc
        x, y = self.x, self.y
        if x.ndim != 1 or x.shape != y.shape or x.size < 2:
            raise ValueError("x, y must be 1-D arrays of the same length >= 2")
        h = np.diff(x)
        if np.any(h <= 0):
            raise ValueError("x must be strictly increasing")
        n = h.size
        # n : number of pieces (n + 1 points)
        D = np.diff(y) / h
        # D : slope of each chord, D_i = (y_{i+1} - y_i) / h_i
        r = 3 * (D[1:] - D[:-1])
        # r : right-hand sides r_1 .. r_{n-1} of the interior equations

        # interior rows i = 1 .. n-1 (index k = i - 1 in these arrays)
        lo, di, up = h[:-1].copy(), 2 * (h[:-1] + h[1:]), h[1:].copy()
        c = np.zeros(n + 1)

        if bc == "natural":
            if n > 1:
                c[1:n] = solve_tridiagonal(lo, di, up, r)
            # c_0 = c_n = 0, so the interior system alone determines c_1 .. c_{n-1}

        elif bc == "not-a-knot":
            if n < 3:
                raise ValueError("not-a-knot needs at least 4 points")
            # S''' continuous at x_1:  h_1 c_0 - (h_0 + h_1) c_1 + h_0 c_2 = 0
            #   -> c_0 = ((h_0 + h_1) c_1 - h_0 c_2) / h_1 ; substituting into row 1 gives
            #   (h_0 + 2 h_1) c_1 + (h_1 - h_0) c_2 = r_1 h_1 / (h_0 + h_1)   (still tridiagonal)
            h0, h1 = h[0], h[1]
            di[0], up[0], r[0] = h0 + 2 * h1, h1 - h0, r[0] * h1 / (h0 + h1)
            # mirror image at the right end, with c_n eliminated
            ha, hb = h[-2], h[-1]
            di[-1], lo[-1], r[-1] = hb + 2 * ha, ha - hb, r[-1] * ha / (ha + hb)
            c[1:n] = solve_tridiagonal(lo, di, up, r)
            c[0] = ((h0 + h1) * c[1] - h0 * c[2]) / h1
            c[n] = ((ha + hb) * c[n - 1] - hb * c[n - 2]) / ha

        elif isinstance(bc, tuple) and len(bc) == 3 and bc[0] == "clamped":
            _, dy0, dyn = bc
            # full (n+1) x (n+1) system: the two end rows come from S'(x_0) = dy0, S'(x_n) = dyn
            #   2 h_0 c_0 + h_0 c_1 = 3 (D_0 - dy0),   h_{n-1} c_{n-1} + 2 h_{n-1} c_n = 3 (dyn - D_{n-1})
            lo_f = np.concatenate([[0.0], lo, [h[-1]]])
            di_f = np.concatenate([[2 * h[0]], di, [2 * h[-1]]])
            up_f = np.concatenate([[h[0]], up, [0.0]])
            r_f = np.concatenate([[3 * (D[0] - dy0)], r, [3 * (dyn - D[-1])]])
            c = solve_tridiagonal(lo_f, di_f, up_f, r_f)

        else:
            raise ValueError('bc must be "natural", "not-a-knot" or ("clamped", dy0, dyn)')

        self.h = h
        self.a = y[:-1]
        self.b = D - h * (2 * c[:-1] + c[1:]) / 3
        self.c = c[:-1]
        self.d = (c[1:] - c[:-1]) / (3 * h)
        # a, b, c, d : coefficients of every piece (length n)

    def _piece(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # first array : int indices
        """Index of the piece containing t, and the local variable u = t - x_i.

        Points outside [x_0, x_n] use the first / last piece (polynomial extrapolation).
        """
        i = np.clip(np.searchsorted(self.x, t, side="right") - 1, 0, self.h.size - 1)
        return i, t - self.x[i]

    def __call__(self, t):
        """Spline value at t (float or array)."""
        t = np.asarray(t, dtype=float)
        i, u = self._piece(t)
        return self.a[i] + u * (self.b[i] + u * (self.c[i] + u * self.d[i]))
        # Horner form of a + b u + c u^2 + d u^3

    def derivative(self, t):
        """Spline first derivative at t (analytic, for arc length in E11/E12)."""
        t = np.asarray(t, dtype=float)
        i, u = self._piece(t)
        return self.b[i] + u * (2 * self.c[i] + 3 * self.d[i] * u)

    def integrate(self):
        """Exact integral of the spline over [x_0, x_n]."""
        h = self.h
        return float(np.sum(h * self.a + h**2 * self.b / 2 + h**3 * self.c / 3 + h**4 * self.d / 4))


def spline_quadrature(xi, fi, bc="natural"):
    """Data-form rule: integrate the interpolating spline exactly."""
    return CubicSpline(xi, fi, bc).integrate()
