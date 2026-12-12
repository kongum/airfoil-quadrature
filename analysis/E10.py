import numpy as np
import matplotlib.pyplot as plt

from naca.shapes import NACA4, Ellipse
from naca.geometry import props_closed, perimeter_graph_s, integrate
from naca.study import (convergence_study, fit_slope, fit_rate, first_below,
                        plot_loglog, plot_semilogy, reference_slope, style_axes, savefig)
from naca.reference import ELLIPSE, NACA0012

ell = Ellipse(1.0, 0.5)
foil = NACA4("0012")

ref_ell = dict(ELLIPSE)
ref_ell["L"] = 4 * integrate(lambda p: np.sqrt((ell.a * np.sin(p)) ** 2 + (ell.b * np.cos(p)) ** 2),
                             0, np.pi / 2, rule="gauss", n=60)
## ref_ell["L"] : reference.ELLIPSE 의 L(4.8442241103)은 10자리뿐 → N = 64 에서 오차가 1e-11 에 멈춘 것처럼 보임.
##               4 ∫_0^{pi/2} sqrt(a^2 sin^2 + b^2 cos^2) dphi 는 [0, pi/2]에서 매끄러워 Gauss n = 60 이면 반올림.

ref_foil = dict(A=NACA0012["A"],
                L=perimeter_graph_s(foil.dyt_ds, lambda s: -foil.dyt_ds(s), 0, 1, rule="gauss", n=200))
## ref_foil : NACA 0012 기준값 — 넓이는 정확값(E8), 둘레는 E9의 기준값


def study(curve, Ns, key, ref, **kw):  # curve, Ns (iterable), key ("A" | "L"), ref (dict), **kw -> tuple (ndarray, ndarray)
    """Error of props_closed(curve, N, **kw)[key] against ref[key] for every N.

    N on the x-axis = number of points on the curve where the integrand is evaluated:
    periodic trapezoid → N (phi = 0 and 2 pi are the same point); with `breaks` → N per piece × pieces.
    """
    pieces = len(set(kw.get("breaks") or ())) or 1
    ## breaks = (0, pi) → 2 조각, breaks 없음 → 1 (한 주기 전체)
    method = lambda N: (props_closed(curve, N, **kw)[key], N * pieces)
    N, err, _ = convergence_study(method, Ns, ref[key], stop_ulp=True)
    return N, err


# --------------------------------------------------------------------------
# (a) Ellipse: exponential convergence
# --------------------------------------------------------------------------
Ns_ell = 2 ** np.arange(3, 8)
## Readme: N = 8, 16, ..., 128
print("(a) Ellipse, periodic trapezoid in phi")
ell_res = {}
for key in ("L", "A"):
    N, err = study(ell, Ns_ell, key, ref_ell)
    ell_res[key] = (N, err)
    print(f"  {key}: " + "  ".join(f"N={n}: {e:.1e}" for n, e in zip(N, err)))
print(f"  perimeter rate: err ~ exp(-{fit_rate(*ell_res['L']):.2f} N)  (fitted before rounding level)")
print("  sanity (Readme §3): perimeter error 4e-3 (N=8), 2e-5 (16), 9e-10 (32), rounding at 64")
print("  area: x y' - y x' = ab is constant in phi, so the trapezoid rule is exact for every N")


# --------------------------------------------------------------------------
# (b) NACA 0012, periodic trapezoid in phi: algebraic because of the corner
# --------------------------------------------------------------------------
Ns_foil = 2 ** np.arange(3, 13)
print("\n(b) NACA 0012, periodic trapezoid in phi (cosine spacing)")
foil_per = {}
for key in ("L", "A"):
    N, err = study(foil, Ns_foil, key, ref_foil)
    foil_per[key] = (N, err)
    print(f"  {key}: measured slope {fit_slope(N, err, tail=4):6.2f}   (corner → expected -2)")


# --------------------------------------------------------------------------
# (b') NACA 0012, no split, Gauss–Legendre over the whole period [0, 2 pi]
# --------------------------------------------------------------------------
print("\n(b') NACA 0012, no split, Gauss–Legendre over [0, 2 pi]")
foil_nosplit_gauss = {}
for key in ("L", "A"):
    N, err = study(foil, Ns_foil, key, ref_foil, rule="gauss")
    foil_nosplit_gauss[key] = (N, err)
    print(f"  {key}: measured slope {fit_slope(N, err, tail=4):6.2f}   (corner at phi = pi inside the interval → algebraic)")


# --------------------------------------------------------------------------
# (c) split at the corner (foil.corners = (0, pi): nose and trailing edge)
# --------------------------------------------------------------------------
print("\n(c) NACA 0012 split at the corners", foil.corners)
foil_split = {} 
for rule, Ns in (("trapezoid", Ns_foil), ("gauss", np.arange(2, 41, 2))):
    for key in ("L", "A"):
        N, err = study(foil, Ns, key, ref_foil, rule=rule, breaks=foil.corners)
        foil_split[rule, key] = (N, err)
        if rule == "gauss":
            print(f"  {rule:<9} {key}: rate exp(-{fit_rate(N, err):.2f} N), error < 1e-13 from N = {first_below(N, err)}")
        else:
            print(f"  {rule:<9} {key}: slope {fit_slope(N, err, tail=4):6.2f}  (pieces not periodic → Euler–Maclaurin h^2 term returns)")


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
ax = ax.ravel()
X_N = "evaluation points N on the curve"
Y_E = "|error| (chord units / chord² units)"

a = ax[0]
N, err = ell_res["L"]
plot_semilogy(a, N, err, "ellipse perimeter", rate=fit_rate(N, err), fmt="o-")

for key, label in (("L", "no split, NACA 0012 perimeter"), ("A", "no split, NACA 0012 area")):
    N, err = foil_per[key]
    keep = N <= 128
    plot_semilogy(a, N[keep], err[keep], label, fmt="s--")
style_axes(a, X_N, Y_E, "(a) periodic trapezoid, semilog: smooth vs cornered")
a.set_ylim(bottom=1e-17)

a = ax[1]
for key, label in (("L", "perimeter"), ("A", "area")):
    N, err = foil_per[key]
    plot_loglog(a, N, err, f"no split, NACA 0012 {label}", slope=fit_slope(N, err, tail=4), fmt="o-", ms=4)
for key, label in (("L", "perimeter"), ("A", "area")):
    N, err = foil_nosplit_gauss[key]
    plot_loglog(a, N, err, f"no split, Gauss, {label}", slope=fit_slope(N, err, tail=4), fmt="s--", ms=4)
N, err = foil_per["L"]
reference_slope(a, N, err[0], -2)
style_axes(a, X_N, Y_E, "(b) NACA 0012, no split (trapezoid vs Gauss): algebraic")

a = ax[2]
for (rule, key), (N, err) in foil_split.items():
    label = f"split, {rule}, {'perimeter' if key == 'L' else 'area'}"
    if rule == "gauss":
        plot_loglog(a, N, err, label, fmt="s--", ms=4)
    else:
        plot_loglog(a, N, err, label, slope=fit_slope(N, err, tail=4), fmt="o-", ms=4)
style_axes(a, X_N, Y_E, "(c) split, log-log: trapezoid vs Gauss")

a = ax[3]
for (rule, key), (N, err) in foil_split.items():
    label = f"split, {rule}, {'perimeter' if key == 'L' else 'area'}"
    if rule == "gauss":
        plot_semilogy(a, N, err, label, rate = fit_rate(N, err), fmt="o-", ms=4)
style_axes(a, X_N, Y_E, "(d) split, Gauss, semilog: spectral")

a.set_ylim(bottom=1e-17)

for a in ax:
    a.title.set_fontsize(10)

savefig(fig, "Figure_E10.pdf")

