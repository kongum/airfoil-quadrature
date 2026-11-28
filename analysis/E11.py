import numpy as np
import matplotlib.pyplot as plt

from naca.shapes import NACA4
from naca.quadrature import simpson_data, gauss_nodes
from naca.spline import spline_quadrature
from naca.geometry import props_polygon, perimeter_graph_s, perimeter_spline
from naca.study import fit_slope, plot_loglog, reference_slope, style_axes, savefig
from naca.reference import NACA0012

foil = NACA4("0012")
A_ref = NACA0012["A"]
L_ref = perimeter_graph_s(foil.dyt_ds, lambda s: -foil.dyt_ds(s), 0, 1, rule="gauss", n=200)
## 기준값 : 넓이는 정확값 (E8), 둘레는 E9 기준값

ns = np.array([10, 20, 40, 80, 160, 320])


def nodes(n, spacing):  # n (int), spacing ("uniform" | "cosine") -> ndarray
    """The n sample abscissae per surface — the same ones NACA4.polygon uses."""
    if spacing == "uniform":
        return np.linspace(0.0, 1.0, n)
    return 0.5 * (1 - np.cos(np.linspace(0.0, np.pi, n)))


def simpson_any(x, f):  # x, f (ndarray) -> float
    """Simpson on data for any number of points.

    simpson_data needs an odd number of points; all n here are even. Then Simpson is applied to the
    first n - 1 points and the last interval [x_{n-2}, x_{n-1}] gets the integral of the quadratic
    through the last three points (exact for quadratics, local error O(h^4) → global order kept).
    """
    if x.size % 2 == 1:
        return simpson_data(x, f)
    x0, x1, x2 = x[-3:]
    f0, f1, f2 = f[-3:]
    g, w = gauss_nodes(2)
    t = (x2 - x1) / 2 * g + (x1 + x2) / 2
    ## 2점 Gauss 는 3차까지 정확 → 2차 보간식의 [x1, x2] 적분이 정확하게 나옴
    p = (f0 * (t - x1) * (t - x2) / ((x0 - x1) * (x0 - x2))
         + f1 * (t - x0) * (t - x2) / ((x1 - x0) * (x1 - x2))
         + f2 * (t - x0) * (t - x1) / ((x2 - x0) * (x2 - x1)))
    ## p : 세 점을 지나는 2차식 (Lagrange 형태) 의 Gauss 노드에서의 값
    return simpson_data(x[:-1], f[:-1]) + (x2 - x1) / 2 * np.sum(w * p)


def sampled(n, spacing):  # n (int), spacing (str) -> dict of errors
    """All area / perimeter estimates from n points per surface; returns |error| of each."""
    x = nodes(n, spacing)
    xu, yu = foil.upper(x)
    xl, yl = foil.lower(x)
    ## 대칭 익형이라 xu = xl = x : 그래프 형태 (y_u - y_l)(x) 를 데이터로 적분할 수 있음
    poly = props_polygon(*foil.polygon(n, spacing))
    est = {
        ("A", "shoelace"):              poly["A"],
        ("A", "Simpson on data"):       simpson_any(x, yu - yl),
        ("A", "spline (natural)"):      spline_quadrature(x, yu - yl, bc="natural"),
        ("A", "spline (not-a-knot)"):   spline_quadrature(x, yu - yl, bc="not-a-knot"),
        ("L", "polygon length"):        poly["L"],
        ("L", "spline arc length"):     perimeter_spline(xu, yu) + perimeter_spline(xl, yl),
    }
    ## perimeter_spline : 각 면(앞전→뒷전)을 누적 현 길이로 매개화한 스플라인의 호 길이, 두 면을 더함
    if spacing == "cosine":
        theta = np.linspace(0.0, np.pi, n)
        est["A", "Simpson in theta"] = simpson_any(theta, (yu - yl) * np.sin(theta) / 2)
        ## 같은 데이터를 theta 에 대해 적분: ∫ (y_u - y_l)(x(theta)) x'(theta) dtheta,  x'(theta) = sin(theta)/2
        ## theta 의 함수로는 매끄러움 → Simpson 본래의 n^-4 (x 에 대한 규칙은 첫 패널 때문에 n^-3)
    ref = {"A": A_ref, "L": L_ref}
    return {k: abs(v - ref[k[0]]) for k, v in est.items()}


results = {}
for spacing in ("uniform", "cosine"):
    rows = [sampled(n, spacing) for n in ns]
    results[spacing] = {k: np.array([r[k] for r in rows]) for k in rows[0]}

print(f"{'':<26}" + "".join(f"{'n=' + str(n):>10}" for n in ns) + "     slope")
for spacing, res in results.items():
    print(f"-- {spacing} spacing")
    for (q, name), err in res.items():
        print(f"  {q} {name:<22}" + "".join(f"{e:10.1e}" for e in err) + f"  {fit_slope(ns, err, tail=4):8.2f}")
print("""
Expected:
  uniform : the sqrt(x) nose limits every area rule to n^-1.5 (eq. (10)). Polygon length also tends
            to n^-1.5, but slowly (pre-asymptotic slope ~ -1.2 at n <= 320; -1.42 at n ~ 2500).
  cosine  : x = (1 - cos theta)/2 clusters points at the nose like x ~ theta^2.
            shoelace / polygon length = trapezoid on the boundary in theta → n^-2.
            Simpson / spline in x: still interpolate sqrt(x) in x; the first panel [0, x_2], x_2 ~ h^2,
            has error ~ x_2^1.5 = h^3 → n^-3, not n^-4.
            Simpson in theta (same data, integrand times x'(theta) = sin(theta)/2) is smooth → n^-4.
            Spline arc length (parametrised by chord length, smooth in theta) → about n^-4.""")



# --------------------------------------------------------------------------
# Figure: rows = area / perimeter, columns = uniform / cosine
# --------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True)
ylabels = {"A": "|error| in area (chord² units)", "L": "|error| in perimeter (chord units)"}
guides = {"uniform": (-1.5,), "cosine": (-2, -3, -4)}

for col, spacing in enumerate(("uniform", "cosine")):
    for row, q in enumerate(("A", "L")):
        a = ax[row, col]
        curves = {name: err for (qq, name), err in results[spacing].items() if qq == q}
        for name, err in curves.items():
            plot_loglog(a, ns, err, name, slope=fit_slope(ns, err, tail=4), fmt="o-", ms=4)
        first = next(iter(curves.values()))
        for p in guides[spacing]:
            reference_slope(a, ns, first[0], p)
        style_axes(a, "points per surface n", ylabels[q],
                   f"({'ab'[col] if row == 0 else 'cd'[col]}) {'area' if q == 'A' else 'perimeter'}, {spacing} spacing")

savefig(fig, "Figure_E11.pdf")
