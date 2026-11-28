import numpy as np
import matplotlib.pyplot as plt

from naca.shapes import NACA4
from naca.geometry import props_polygon, props_closed, area_graph
from naca.montecarlo import hit_or_miss, hit_or_miss_stratified, repeat
from naca.study import (counted, convergence_study, fit_slope, plot_loglog, reference_slope,
                        style_axes, savefig)
from naca.reference import NACA2412, NACA0012

SEED = 20261127
M = 50
N_POLY = 100
## N_POLY : 다각형의 면당 점 수 (2 N_POLY - 2 개의 변). 점 하나 판정 비용이 변 수에 비례하므로 적당히
K = 100
## K : 층화 칸 수 (10 x 10). 모든 N 이 K 의 배수가 되도록 N 목록을 고름

foil = NACA4("2412")
X, Y = foil.polygon(N_POLY, "cosine")
A_poly = props_polygon(X, Y)["A"]
A_true = props_closed(foil, 64, rule="gauss", breaks=foil.corners)["A"]
## A_true : 가장 정확한 결정론적 값 (E10 방식: 꼭짓점에서 나눈 Gauss)
print(f"NACA 2412: polygon ({N_POLY} points/surface, cosine) area {A_poly:.8f}")
print(f"           true area (closed form, split Gauss)      {A_true:.8f}   (Readme §3: {NACA2412['A']})")
print(f"           polygon - true = {A_poly - A_true:.1e}  (below the MC error at every N used here)\n")

x0, x1, y0, y1 = X.min(), X.max(), Y.min(), Y.max()
boxes = {
    "tight box": (x0, x1, y0, y1),
    "loose box [0,1]×[-0.5,0.5]": (0.0, 1.0, -0.5, 0.5),
}
## 상자가 작을수록 p = A / A_box 가 커져 분산 p(1-p) A_box^2 / N 이 작아짐 (Section 1.4)

Ns = np.array([100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000])

estimators = {
    name: (lambda N, box=box: (lambda rng: hit_or_miss(X, Y, N, rng, box=box)))
    for name, box in boxes.items()
}
estimators[f"stratified, K = {K}, tight box"] = (
    lambda N: (lambda rng: hit_or_miss_stratified(X, Y, N, K, rng, box=boxes["tight box"])))
## estimators[name](N) → repeat 에 넘길 함수 rng -> (A_hat, (lo, hi), hits...)

grids = {name: Ns for name in estimators}
grids[f"stratified, K = {K}, tight box"] = Ns[Ns >= 2 * K]
## 층화는 칸마다 점이 2개 이상이어야 칸별 분산(→ 신뢰구간)을 추정할 수 있음. N = K 이면 구간 폭이 0

mc = {}
print(f"Monte Carlo, M = {M} repetitions, seed {SEED}")
print(f"{'variant':<30} {'N':>9} {'RMS':>9} {'coverage':>9}")
for name, make in estimators.items():
    grid = grids[name]
    rms, cov = np.empty(grid.size), np.empty(grid.size)
    for i, N in enumerate(grid):
        rms[i], cov[i] = repeat(make(N), M, [SEED, int(N)], A_poly)
        ## repeat : 독립 시드 M 개로 반복 → (RMS 오차, 95 % 구간 포함률). 시드는 (SEED, N) 으로 고정
    mc[name] = (grid, rms, cov)
    for N, r, c in zip(grid, rms, cov):
        print(f"{name:<30} {N:9d} {r:9.2e} {c:9.2f}")
    print(f"{'':<30} slope {fit_slope(grid, rms):.3f}  (predicted -0.5)\n")


def var_ratio(base, other):  # -> float, mean over the common N of RMS_base^2 / RMS_other^2
    Nb, rb, _ = mc[base]
    No, ro, _ = mc[other]
    common = np.intersect1d(Nb, No)
    return float(np.mean(rb[np.isin(Nb, common)] ** 2 / ro[np.isin(No, common)] ** 2))


A_tight = (x1 - x0) * (y1 - y0)
var12 = lambda A_box: (A_poly / A_box) * (1 - A_poly / A_box) * A_box ** 2
## var12 : 식 (12)의 N Var[A_hat] = p (1 - p) A_box^2
loose_name, strat_name = list(estimators)[1], list(estimators)[2]
print("Variance reduction (factor by which the variance drops, mean over N)")
print(f"  loose box -> tight box : {var_ratio(loose_name, 'tight box'):6.1f}   (eq. (12): {var12(1.0) / var12(A_tight):.1f})")
print(f"  tight box -> stratified: {var_ratio('tight box', strat_name):6.1f}")
tight = mc["tight box"][1]


# --------------------------------------------------------------------------
# Deterministic methods of E8 (NACA 0012 area, graph form) for comparison
# --------------------------------------------------------------------------
yu, yl = NACA4("0012").yt, (lambda x: -NACA4("0012").yt(x))


def area(rule, n, subst):  # same as analysis/E08.py
    return counted(lambda yu_c, n: area_graph(yu_c, yl, 0, 1, rule=rule, n=n, tol=None, subst=subst), yu, n)


det = {
    "trapezoid in x (E8a)":       convergence_study(lambda n: area("trapezoid", n, False), 2 ** np.arange(2, 17), NACA0012["A"]),
    "Simpson after x = s² (E8b)": convergence_study(lambda n: area("simpson", n, True), 2 ** np.arange(2, 11), NACA0012["A"]),
    "Gauss after x = s² (E8b)":   convergence_study(lambda n: area("gauss", n, True), np.arange(1, 6), NACA0012["A"]),
}

C = np.exp(np.mean(np.log(tight * np.sqrt(mc["tight box"][0]))))
## C : RMS ≈ C N^-1/2 의 상수 (tight box, 로그 평균으로 추정) → 목표 오차 eps 에 필요한 N = (C / eps)^2
print("\nEvaluations needed to reach a target error")
print(f"{'target':>8} {'MC (tight box)':>15}" + "".join(f"{k:>28}" for k in det))
for eps in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
    cells = []
    for N, err, _ in det.values():
        hit = np.nonzero(err <= eps)[0]
        cells.append(f"{N[hit[0]]:28d}" if hit.size else f"{'> ' + str(N[-1]):>28}")
    print(f"{eps:8.0e} {(C / eps) ** 2:15.1e}" + "".join(cells))
print("""
  Monte Carlo is not competitive for this smooth, simple outline at any accuracy shown: already at 1e-2 the
  singular trapezoid rule needs fewer evaluations, and the gap widens because MC costs ~eps^-2 while the
  trapezoid rule in x costs ~eps^-2/3 (error N^-1.5) and the substituted rules far less.
  It would win for a region that is a union of many irregular pieces: deterministic rules then need
  a parametrisation of every boundary piece and lose their order at every corner and junction,
  while hit-or-miss needs only an inside/outside test and keeps N^-1/2 regardless of the geometry.""")


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=(1.6, 1)))

a = ax[0]
for name, (grid, rms, _) in mc.items():
    plot_loglog(a, grid, rms, f"MC, {name}", slope=fit_slope(grid, rms), fmt="o-", ms=4)
reference_slope(a, Ns, tight[0], -0.5, label="$N^{-1/2}$")
for name, (N, err, _) in det.items():
    plot_loglog(a, N, err, name, fmt="s--", ms=3, alpha=0.8)
style_axes(a, "function evaluations / random points N", "|error| in area (chord² units)",
           "(a) hit-or-miss RMS (NACA 2412) vs deterministic rules (E8, NACA 0012)")
a.set_ylim(1e-12, 1)

a = ax[1]
band = 1.96 * np.sqrt(0.95 * 0.05 / M)
a.axhspan(0.95 - band, 0.95 + band, color="gray", alpha=0.2, label=f"0.95 ± binomial 95 % band (M = {M})")
a.axhline(0.95, color="gray", lw=1)
for name, (grid, _, cov) in mc.items():
    a.plot(grid, cov, "o-", ms=4, label=name)
a.set_xscale("log")
a.set_ylim(0.6, 1.02)
style_axes(a, "random points N", "coverage of the 95 % interval", "(b) confidence-interval coverage")

savefig(fig, "Figure_E13.pdf")
