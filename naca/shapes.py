"""E4 — Outline generators.

Notation follows Readme.pdf: phi is the curve parameter, theta is the camber-line angle.

Every closed shape exposes the same curve interface, so geometry.props_closed
works on all of them:

    curve.point(phi)    -> (x, y)
    curve.d_point(phi)  -> (dx/dphi, dy/dphi)
    curve.period        -> (phi0, phi1), traversed counter-clockwise
    curve.corners       -> parameter values where the curve has a corner (E10 split)
"""

import numpy as np
# numpy : array operations (allowed library)

def sign(phi: float | np.ndarray) -> np.ndarray:  # result dtype float, -1.0 or +1.0
    """-1 on [0, pi), +1 on [pi, 2pi) (mod 2pi); works on arrays."""
    return np.where(np.mod(phi, 2 * np.pi) < np.pi, -1.0, 1.0)


class NACA4:
    """NACA four-digit section, chord 1. NACA4("0012"), NACA4("2412")."""

    def __init__(self, code: str) -> None:  # code : 4 digits
        if len(code) != 4 or not code.isdigit():
            raise ValueError("code must be four digits, e.g. '0012'")

        self.code = code
        self.m = int(code[0]) / 100
        self.p = int(code[1]) / 10
        self.t = int(code[2:]) / 100

        self.period = (0.0, 2 * np.pi)
        self.corners: tuple[float, ...] = (0.0, np.pi)   # phi = pi is the trailing edge (phi = 0 ≡ 2pi is the nose, smooth)

        if self.m > 0:
            if not 0 < self.p < 1:
                raise ValueError("cambered section needs 0 < p < 1")
            phi_p = 2 * np.arcsin(np.sqrt(self.p))
            self.corners = (0.0, phi_p, np.pi, 2 * np.pi - phi_p)

    @property
    def symmetric(self) -> bool:
        return self.m == 0

    # ---- thickness, eq. (1) -------------------------------------------------
    def yt(self, x: float | np.ndarray) -> np.ndarray:  # x in 0..1; result dtype float
        x = np.asarray(x, dtype=float)
        return 5 * self.t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                             + 0.2843 * x**3 - 0.1036 * x**4)

    def dyt_ds(self, s: float | np.ndarray) -> np.ndarray:  # s in 0..1; result dtype float
        """d/ds yt(s^2) — smooth (polynomial) in s."""
        # thickness derivative after the substitution x = s^2: d/ds [y_t(s^2)]
        s = np.asarray(s, dtype=float)
        return 5 * self.t * (0.2969 - 0.2520 * s - 1.4064 * s**3 + 1.7058 * s**5 - 0.8288 * s**7)

    # ---- camber, eqs. (2)–(3) ------------------------------------------------
    def _camber(self, x: float | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        if self.symmetric:
            z = np.zeros_like(x)
            return z, z, z

        m, p = self.m, self.p
        front = x <= p
        # front : bool array, True where x <= p (front part)

        k = np.where(front, m / p**2, m / (1 - p) ** 2)
        yc = np.where(front, k * (2 * p * x - x * x), k * ((1 - 2 * p) + 2 * p * x - x * x))
        dyc = k * (2 * p - 2 * x)
        d2yc = -2 * k
        return yc, dyc, d2yc

    def yc(self, x: float | np.ndarray) -> np.ndarray:  # result dtype float
        """Camber line, eq. (2)."""
        return self._camber(x)[0]

    def _surface(self, x: float | np.ndarray, sigma) -> tuple[np.ndarray, np.ndarray]:  # sigma : +1 upper | -1 lower
        # sigma = +1 -> upper surface (x - y_t sin(theta), y_c + y_t cos(theta)), sigma = -1 -> lower surface
        x = np.asarray(x, dtype=float)
        yt = self.yt(x)
        yc, dyc, _ = self._camber(x)
        theta = np.arctan(dyc)

        return x - sigma * yt * np.sin(theta), yc + sigma * yt * np.cos(theta)

    def upper(self, x: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(xu, yu) as functions of the camber-line coordinate x, eq. (3)."""
        return self._surface(x, +1.0)

    def lower(self, x: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._surface(x, -1.0)

    # ---- closed curve in phi (cosine spacing): x = sin^2(phi/2) --------------
    # phi in [0, pi): lower surface nose -> tail;  [pi, 2pi): upper surface tail -> nose  => CCW
    # With x = sin^2(phi/2), sqrt(x) = sin(phi/2) is smooth in phi, so the leading-edge singularity disappears.

    def point(self, phi: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # phi in 0..2pi
        # outline coordinates (X, Y) at parameter phi; sign(phi) = -1 -> lower surface, +1 -> upper surface
        phi = np.asarray(phi, dtype=float)
        sig = sign(phi)
        u = np.sin(phi / 2)
        x = u * u
        # x : camber-line coordinate (uniform phi gives cosine spacing)
        yt = self.yt(x)
        yc, dyc, _ = self._camber(x)
        # yc, dyc : camber height and slope (second derivative unused, discarded as _)
        theta = np.arctan(dyc)
        # theta : camber-line angle theta = arctan(y_c') (theta in eq. (3))
        return x - sig * yt * np.sin(theta), yc + sig * yt * np.cos(theta)

    def d_point(self, phi: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # phi in 0..2pi
        # derivative w.r.t. phi (dX/dphi, dY/dphi); needed for Green's-theorem line integrals and arc length
        # differentiate X = x - s*y_t*sin(theta), Y = y_c + s*y_t*cos(theta) in phi (chain rule, ' = d/dphi):
        #   dX = x' - s (y_t' sin(theta) + y_t cos(theta) theta'),   dY = y_c' x' + s (y_t' cos(theta) - y_t sin(theta) theta')
        #   x' = 2u u',  y_t' = (d/du y_t(u^2)) u'  (substitution s = u keeps it finite at the nose),
        #   theta' = y_c'' / (1 + y_c'^2) * x'
        phi = np.asarray(phi, dtype=float)
        sig = sign(phi)
        u, du = np.sin(phi / 2), np.cos(phi / 2) / 2
        # u = sin(phi/2), du = du/dphi = cos(phi/2) / 2
        x, dx = u * u, 2 * u * du
        # x : camber-line coordinate, dx : dx/dphi = 2u*u'
        yt, dyt = self.yt(x), self.dyt_ds(u) * du
        # yt : half-thickness, dyt : dy_t/dphi = (d/du y_t(u^2)) * u', computed without the sqrt(x) singularity
        yc, dyc, d2yc = self._camber(x)
        # yc, dyc, d2yc : camber height, slope, second derivative
        theta = np.arctan(dyc)
        # theta : camber-line angle theta = arctan(y_c') (theta in eq. (3))
        dtheta = d2yc / (1 + dyc**2) * dx
        # dtheta : dtheta/dphi = y_c''/(1 + y_c'^2) * dx/dphi (derivative of arctan times the chain rule)
        c, s = np.cos(theta), np.sin(theta)
        # c, s : cos(theta), sin(theta) (precomputed, used in both components)
        return dx - sig * (dyt * s + yt * c * dtheta), dyc * dx + sig * (dyt * c - yt * s * dtheta)
        # returns (dX/dphi, dY/dphi), exactly the dX, dY formulas above


    # ---- point samples -------------------------------------------------------
    def polygon(self, n: int, spacing: str = "cosine") -> tuple[np.ndarray, np.ndarray]:  # spacing : "uniform" | "cosine"
        """Closed CCW polygon (X, Y) with n points per surface, spacing "uniform" | "cosine".

        Lower surface nose -> tail (n points), then upper surface tail -> nose without the
        shared tail / nose points: 2n - 2 vertices, last vertex not repeated.
        """

        if n < 2:
            raise ValueError("n must be >= 2")

        if spacing == "uniform":
            x = np.linspace(0.0, 1.0, n)
        elif spacing == "cosine":
            x = 0.5 * (1 - np.cos(np.linspace(0.0, np.pi, n)))
        else:
            raise ValueError('spacing must be "uniform" or "cosine"')

        xl, yl = self.lower(x)
        xu, yu = self.upper(x[-2:0:-1])
        return np.concatenate([xl, xu]), np.concatenate([yl, yu])
        # returns (X, Y) of lower + upper surfaces joined, length 2n - 2



class Ellipse:
    """x = a cos(phi), y = b sin(phi), CCW."""

    def __init__(self, a: float = 1.0, b: float = 0.5) -> None:
        self.a, self.b = a, b
        self.period = (0.0, 2 * np.pi)
        self.corners = ()

    def point(self, phi: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # phi in 0..2pi
        # coordinates at parameter phi: (x, y) = (a cos(phi), b sin(phi))
        phi = np.asarray(phi, dtype=float)
        return self.a * np.cos(phi), self.b * np.sin(phi)

    def d_point(self, phi: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # phi in 0..2pi
        # derivative w.r.t. phi: (dx/dphi, dy/dphi) = (-a sin(phi), b cos(phi))
        phi = np.asarray(phi, dtype=float)
        return -self.a * np.sin(phi), self.b * np.cos(phi)

    # graph form on [-a, a]: y as a function of x
    def upper(self, x: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        return x, self.b * np.sqrt(np.maximum(1 - (x / self.a) ** 2, 0))

    def lower(self, x: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = self.upper(x)
        return x, -y

    # using AI
    def polygon(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """n vertices, CCW, without repeating the first."""
        # CCW polygon with n vertices (first vertex not repeated at the end)
        # phi_k = 2*pi*k / n, k = 0..n-1 (uniform spacing)
        phi = 2 * np.pi * np.arange(n) / n
        # phi : n parameter values in [0, 2pi) (2pi excluded, same point as 0)
        return self.point(phi)
        # builds the (x, y) coordinate arrays with self.point and returns them
