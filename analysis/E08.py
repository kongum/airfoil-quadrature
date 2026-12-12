import numpy as np
import matplotlib.pyplot as plt

from naca.shapes import NACA4
from naca.quadrature import romberg
from naca.geometry import area_graph
from naca.study import (counted, convergence_study, fit_slope, first_below,
                        plot_loglog, reference_slope, style_axes, savefig)

foil = NACA4("0012")
yu = foil.yt
yl = lambda x: -foil.yt(x)

# --------------------------------------------------------------------------
# Area through the E6 routine area_graph (eq. (4)), counting evaluations
# --------------------------------------------------------------------------
def area(rule, n, subst):  # rule (str), n (int), subst (bool) -> tuple (float, int)
    """A = area_graph(yu, yl, 0, 1) with the given rule; returns (value, number of integrand evaluations)."""
    return counted(lambda yu_c, n: area_graph(yu_c, yl, 0, 1, rule=rule, n=n, tol=None, subst=subst),
                   yu, n)

coef = np.array([0.2969, -0.1260, -0.3516, 0.2843, -0.1036])
powers = np.array([0.5, 1, 2, 3, 4])
exact = 2 * 5 * foil.t * np.sum(coef / (powers + 1))
## exact : exact area, applying ∫_0^1 x^k dx = 1/(k+1) term by term (E2)


ns = 2 ** np.arange(2, 13)
## ns : number of trapezoid / Simpson subintervals, 4 ~ 4096  (evaluations N = n + 1)
levels = np.arange(2, 14)
## levels : number of Romberg rows, 2 ~ 13  (N = 2^(levels-1) + 1, same nodes as the trapezoid rule)

methods = {
    "trapezoid": ("trapezoid", ns),
    "Simpson":   ("simpson",   ns),
    "Romberg":   ("romberg",   levels),
    "Gauss":     ("gauss",     None),
}

cases = [
    ("(a) variable x",     False, np.arange(1, 41),
     {"trapezoid": -1.5, "Simpson": -1.5, "Romberg": -1.5, "Gauss": -3.0}),
    ("(b) after x = s²",   True,  np.arange(1, 9),
     {"trapezoid": -2.0, "Simpson": -4.0, "Romberg": None, "Gauss": None}),
]
# title, substitute, gauss_ns, predicted

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
results = {}

for ax, (title, subst, gauss_ns, predicted) in zip(axes[:2], cases):
    print(title)
    print(f"  {'method':<10} {'measured':>9} {'predicted':>10}")
    for name, (rule, grid) in methods.items():
        if rule == "gauss":
            grid = gauss_ns
        
        N, err, _ = convergence_study(lambda n: area(rule, n, subst), grid, exact, stop_ulp=True)
        results[title, name] = (N, err)
        p_th = predicted[name]

        if p_th is None:  ## no predicted slope: error drops to rounding level quickly -> report the first N with error < 1e-14
            reach = first_below(N, err, 1e-14)
            print(f"  {name:<10} {'—':>9} {'exact':>10}   error < 1e-14 from N = {reach}")
            plot_loglog(ax, N, err, name, fmt="o-", ms=4)
        else:  ## algebraic convergence: fit the slope on the last 4 points and print it next to the prediction
            p = fit_slope(N, err, tail=4)
            print(f"  {name:<10} {p:9.2f} {p_th:10.1f}")
            plot_loglog(ax, N, err, name, slope=p, fmt="o-", ms=4)

    drawn = set()

    for name, p_th in predicted.items():
        if p_th is None or p_th in drawn:
            continue
        N, err = results[title, name]
        reference_slope(ax, N, err[0], p_th)
        drawn.add(p_th)
    
    N_tr, e_tr = results[title, "trapezoid"]
    style_axes(ax, "function evaluations N", "|error| in area (chord² units)", title)

    ## Readme §3 sanity check: trapezoid error with n = 16 and 512 subintervals
    e16, e512 = e_tr[ns == 16][0], e_tr[ns == 512][0]
    print(f"  sanity (Readme §3): trapezoid error n=16 {e16:.1e}, n=512 {e512:.1e}")
    print()


# --------------------------------------------------------------------------
# (c) Romberg in x: where the extrapolation goes wrong
# --------------------------------------------------------------------------
_, R = romberg(lambda x: yu(x) - yl(x), 0, 1, 10, return_table=True)
## romberg called directly: the whole tableau R is needed below; geometry.integrate(rule="romberg") returns only the value
E = np.abs(R[1:, 1:] - exact)
rows = E.shape[0]
N_rows = 2 ** np.arange(rows) + 1
## N_rows : number of function evaluations used up to row i

print("(c) Romberg tableau in x: |R[i,j] - A|   (rows = levels, cols = extrapolation order)")
with np.printoptions(precision=1, linewidth=160):  ## print with 1 significant digit, up to 160 chars per line
    print(np.where(np.tril(np.ones_like(E)) > 0, E, np.nan))  ## lower triangle = computed entries; upper triangle shown as nan

print("\n    error ratio between successive rows, E[i-1, j] / E[i, j]")
print("    expected if the expansion were in h^2, h^4, ...:  4, 16, 64, ...;   with h^1.5:  2^1.5 = 2.83")
ratio = E[:-1] / E[1:]
for j in range(4):
    r = ratio[j + 1:, j]
    print(f"    column {j + 1}: last ratios {np.array2string(r[-3:], precision=2)}   (ideal {4 ** (j + 1):>3})")
## column j assumes it removes the h^2, ..., h^(2j) terms -> ideal error ratio 4^(j+1)
## in practice every column is near 2.83: the leading remaining error term is h^1.5, which extrapolation cannot remove
gain = E[-1, 0] / np.diag(E)[-1]
print(f"\n    last row: trapezoid error {E[-1, 0]:.2e}, Romberg diagonal {np.diag(E)[-1]:.2e}  "
      f"-> extrapolation gains only a factor {gain:.1f}")

ax = axes[2]
for j in range(5):
    plot_loglog(ax, N_rows[j:], E[j:, j], f"column {j + 1}" + (" (trapezoid)" if j == 0 else ""),
                slope=fit_slope(N_rows[j:], E[j:, j], tail=4), fmt="o-", ms=4)
plot_loglog(ax, N_rows, np.diag(E), "diagonal R[i,i]", fmt="k^--", ms=5)
reference_slope(ax, N_rows, E[0, 0], -1.5, label="$N^{-1.5}$")
reference_slope(ax, N_rows, E[0, 0], -4, label="$N^{-4}$ (what column 2 should give)", linestyle=":")
style_axes(ax, "function evaluations N", "|error| in area (chord² units)",
           "(c) Romberg tableau in x: all columns stay at $N^{-1.5}$")
ax.set_ylim(bottom=1e-9)

savefig(fig, "Figure_E08.pdf")
