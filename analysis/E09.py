import numpy as np
import matplotlib.pyplot as plt

from naca.shapes import NACA4
from naca.geometry import integrate, perimeter_graph_s
from naca.study import (counted, convergence_study, fit_slope, first_below,
                        plot_loglog, reference_slope, style_axes, savefig)

foil = NACA4("0012")
t = foil.t
c = 5 * t * 0.2969


def dyt_dx(x):  # x (float or ndarray) -> ndarray
    """y_t'(x), eq. (1) differentiated in x: infinite at x = 0."""
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore"):
        return 5 * t * (0.2969 / (2 * np.sqrt(x)) - 0.1260 - 2 * 0.3516 * x
                        + 3 * 0.2843 * x**2 - 4 * 0.1036 * x**3)
    ## errstate : x = 0 에서 0으로 나누는 경고만 숨김 (값은 inf 그대로)


def arc_x(x):  # x (float or ndarray) -> ndarray
    """Unsubstituted perimeter integrand 2 sqrt(1 + y_t'^2) (upper + lower, y_l' = -y_t')."""
    return 2 * np.sqrt(1 + dyt_dx(x) ** 2)


dyu = foil.dyt_ds
dyl = lambda s: -foil.dyt_ds(s)


# --------------------------------------------------------------------------
# Reference value
# --------------------------------------------------------------------------
L_ref = perimeter_graph_s(dyu, dyl, 0, 1, rule="gauss", n=200)

print("Reference value")
print(f"  L_ref (graph form, x = s^2, Gauss n=200)    = {L_ref:.15f}")


# --------------------------------------------------------------------------
# 1. Substituted integral (x = s^2)
# --------------------------------------------------------------------------
def perimeter(rule, n):  # rule (str), n (int) -> tuple (float, int)
    """perimeter_graph_s with the given rule; returns (value, number of integrand evaluations)."""
    return counted(lambda dyu_c, n: perimeter_graph_s(dyu_c, dyl, 0, 1, rule=rule, n=n), dyu, n)


studies = {
    # label:      (rule, grid, predicted slope; None = spectral)
    "trapezoid": ("trapezoid", 2 ** np.arange(2, 12), -2),
    "Simpson":   ("simpson",   2 ** np.arange(2, 12), -4),
    "Gauss":     ("gauss",     np.arange(2, 31, 2),   None),
}

print("\n1. Substituted integral (x = s^2):  error vs N")
sub = {}
for name, (rule, grid, p_th) in studies.items():
    N, err, _ = convergence_study(lambda n: perimeter(rule, n), grid, L_ref)
    sub[name] = (N, err, p_th)
    if p_th is None:
        print(f"  {name:<10} spectral: error < 1e-13 from N = {first_below(N, err)}")
    else:
        print(f"  {name:<10} measured slope {fit_slope(N, err, tail=4):6.2f}   predicted {p_th}")


# --------------------------------------------------------------------------
# 2. Adaptive Simpson on the unsubstituted integrand, [1e-6, 1]
# --------------------------------------------------------------------------
a4, tol4 = 1e-6, 1e-8
nodes = []


def arc_x_recorded(x):  # x (float) -> float
    """arc_x that also appends every x it is evaluated at to nodes (figures (b), (c))."""
    nodes.append(x)
    return arc_x(x)
    ## adaptive Simpson 은 x 를 하나씩 넘김 → 평가한 x 가 모두 nodes 에 쌓임


L_ad, n_ad = counted(lambda f: integrate(f, a4, 1, rule="adaptive", tol=tol4), arc_x_recorded)
nodes = np.unique(nodes)
widths, mids = np.diff(nodes), 0.5 * (nodes[:-1] + nodes[1:])
near = mids < 1e-2
p_w = fit_slope(mids[near], widths[near], floor=0)
cut = 2 * c * np.sqrt(a4)

print(f"\n2. Adaptive Simpson on [1e-6, 1], tol = {tol4:g}:  {n_ad} evaluations, {nodes.size} distinct nodes")
print(f"  value {L_ad:.10f};  L_ref - value = {L_ref - L_ad:.3e}  vs  cut-off piece 2c·sqrt(1e-6) = {cut:.3e}")
print(f"  nodes with x < 1e-3: {np.sum(nodes < 1e-3)} of {nodes.size}")
print(f"  local spacing h(x) ~ x^{p_w:.2f} near the nose "
      f"(prediction ~ x^1.125: Simpson local error h^5 f'''' ~ h^5 x^-4.5 balanced against tol·h)")


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
Y_L = "|error| in perimeter (chord units)"

a = ax[0]
for name, (N, err, p_th) in sub.items():
    plot_loglog(a, N, err, name, slope=fit_slope(N, err, tail=4) if p_th else None, fmt="o-", ms=4)
    if p_th:
        reference_slope(a, N, err[0], p_th)
style_axes(a, "function evaluations N", Y_L, r"(a) after $x = s^2$: smooth integrand")

a = ax[1]
a.hist(nodes, bins=np.logspace(-6, 0, 25), color="C2", edgecolor="white")
a.set_xscale("log")
style_axes(a, "x (chord units, log scale)", "number of nodes per bin",
           f"(b) adaptive Simpson nodes on [1e-6, 1], tol {tol4:g} ({nodes.size} nodes)", legend=False)

a = ax[2]
plot_loglog(a, mids, widths, f"local spacing h(x)  (~ x^{p_w:.2f})", fmt=".", ms=3, color="C2")
plot_loglog(a, mids, arc_x(mids) * 1e-4, r"integrand $2\sqrt{1+y_t'^2}$ ($\times 10^{-4}$)", fmt="-", color="C3")
h_ideal = 0.25 * (16 * 30720 * tol4 / (105 * c * (1 - a4))) ** 0.25 * mids ** 1.125
## h_ideal : 적응 Simpson 이 받아들이는 가장 큰 간격 (accept |S2 - S1| = H^5 |f''''| / 3072 < 10 tol H / (b - a),
## 점 간격 h = H / 4) 에 앞전 근사 f'''' ≈ (105/16) c x^-4.5 를 넣은 것 → 0.0318 x^1.125, x < 1e-2 에서 정확
plot_loglog(a, mids, h_ideal, r"$h_{ideal} \approx 0.0318\,x^{9/8}$", fmt="--", color="k")
style_axes(a, "x (chord units)", "spacing (chord units)", "(c) spacing shrinks where the integrand blows up")

savefig(fig, "Figure_E09.pdf")
