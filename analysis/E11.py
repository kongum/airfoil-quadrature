import numpy as np
import matplotlib.pyplot as plt

from naca.shapes import NACA4
from naca.quadrature import simpson_data
from naca.spline import spline_quadrature
from naca.geometry import props_polygon, perimeter_graph_s, perimeter_spline
from naca.study import fit_slope, plot_loglog, reference_slope, style_axes, savefig, ROUNDING
from naca.reference import NACA0012

foil = NACA4("0012")
A_ref = NACA0012["A"]
L_ref = perimeter_graph_s(foil.dyt_ds, lambda s: -foil.dyt_ds(s), 0, 1, rule="gauss", n=200)
## 기준값 : 넓이는 정확값 (E8), 둘레는 E9 기준값

ns = np.array([10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120])


def nodes(n, spacing):  # n (int, number of intervals), spacing ("uniform" | "cosine") -> ndarray (n + 1 points)
    """The n + 1 sample abscissae per surface (n intervals) — the same ones NACA4.polygon(n + 1) uses."""
    if spacing == "uniform":
        return np.linspace(0.0, 1.0, n + 1)
    return 0.5 * (1 - np.cos(np.linspace(0.0, np.pi, n + 1)))


def sampled(n, spacing):  # n (int, number of intervals), spacing (str) -> dict of errors
    """All area / perimeter estimates from n intervals (n + 1 points) per surface; returns |error| of each."""
    x = nodes(n, spacing)
    xu, yu = foil.upper(x)
    xl, yl = foil.lower(x)
    ## 대칭 익형이라 xu = xl = x : 그래프 형태 (y_u - y_l)(x) 를 데이터로 적분할 수 있음
    poly = props_polygon(*foil.polygon(n + 1, spacing))
    ## NACA4.polygon 의 인자는 점 개수 → n 구간이면 n + 1
    est = {
        ("A", "shoelace"):              poly["A"],
        ("A", "Simpson on data"):       simpson_data(x, yu - yl),
        ("A", "spline (natural)"):      spline_quadrature(x, yu - yl, bc="natural"),
        ("A", "spline (not-a-knot)"):   spline_quadrature(x, yu - yl, bc="not-a-knot"),
        ("L", "polygon length"):        poly["L"],
        ("L", "spline arc length"):     perimeter_spline(xu, yu) + perimeter_spline(xl, yl),
    }
    ## perimeter_spline : 각 면(앞전→뒷전)을 누적 현 길이로 매개화한 스플라인의 호 길이, 두 면을 더함
    if spacing == "cosine":
        del est["A", "Simpson on data"]
        ## 코사인 간격에서 Simpson-on-data 는 theta 에 대한 Simpson (아래) 으로 대신함
        theta = np.linspace(0.0, np.pi, n + 1)
        g = (yu - yl) * np.sin(theta) / 2
        ## g : 같은 데이터를 theta 에 대해 적분할 피적분함수, ∫ (y_u - y_l)(x(theta)) x'(theta) dtheta,  x'(theta) = sin(theta)/2
        est["A", "Simpson in theta"] = simpson_data(theta, g)
        ## theta 의 함수로는 매끄러움 → Simpson 본래의 n^-4 (x 에 대한 규칙은 첫 패널 때문에 n^-3)
        est["A", "spline (natural)"] = spline_quadrature(theta, g, bc="natural")
        est["A", "spline (not-a-knot)"] = spline_quadrature(theta, g, bc="not-a-knot")
        ## 코사인 간격의 스플라인도 theta 에 대해 보간 (x 에 대해 보간하면 sqrt(x) 때문에 n^-3)
    ref = {"A": A_ref, "L": L_ref}
    return {k: abs(v - ref[k[0]]) for k, v in est.items()}


FLOOR = {("cosine", "A", "spline (not-a-knot)"): 1e-16}
## 곡선별 fit_slope 의 floor (없으면 ROUNDING = 1e-14) : cosine not-a-knot 은 오차 부호가 n ~ 160-190 에서 바뀐 뒤
## n^-4 로 2.9e-16 (n = 2560) 까지 매끄럽게 줄어듦 → 1e-14 로 자르면 점근 구간이 빠지고 부호 변화 구간이 기울기에 섞임


results = {}
for spacing in ("uniform", "cosine"):
    rows = [sampled(n, spacing) for n in ns]
    results[spacing] = {k: np.array([r[k] for r in rows]) for k in rows[0]}

print(f"{'':<26}" + "".join(f"{'n=' + str(n):>10}" for n in ns) + "     slope")
for spacing, res in results.items():
    print(f"-- {spacing} spacing")
    for (q, name), err in res.items():
        print(f"  {q} {name:<22}" + "".join(f"{e:10.1e}" for e in err) + f"  {fit_slope(ns, err, tail=3, floor=FLOOR.get((spacing, q, name), ROUNDING)):8.2f}")
print("""
Expected:
  uniform : the sqrt(x) nose limits every area rule to n^-1.5 (eq. (10)). Polygon length also tends
            to n^-1.5, but slowly (pre-asymptotic slope ~ -1.2 at n <= 320; -1.42 at n ~ 2500).
  cosine  : x = (1 - cos theta)/2 clusters points at the nose like x ~ theta^2.
            shoelace / polygon length = trapezoid on the boundary in theta → n^-2.
            spline in theta (same integrand as Simpson in theta) is smooth: not-a-knot → n^-4 or faster;
            natural forces S'' = 0 at the ends although g''(0) != 0 (g ~ theta^2 at the nose) → degraded to n^-3.
            (Interpolating in x instead would still see sqrt(x): first panel x_2 ~ h^2 → h^3, n^-3.)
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
            plot_loglog(a, ns, err, name, slope=fit_slope(ns, err, tail=3, floor=FLOOR.get((spacing, q, name), ROUNDING)),
                        fmt="o-", ms=4)
        first = next(iter(curves.values()))
        for p in guides[spacing]:
            reference_slope(a, ns, first[0], p)
        style_axes(a, "intervals per surface n", ylabels[q],
                   f"({'ab'[col] if row == 0 else 'cd'[col]}) {'area' if q == 'A' else 'perimeter'}, {spacing} spacing")

savefig(fig, "Figure_E11.pdf")
