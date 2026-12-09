import numpy as np
import matplotlib.pyplot as plt

from naca.shapes import NACA4
from naca.geometry import props_polygon, perimeter_graph_s, perimeter_spline
from naca.study import plot_loglog, style_axes, savefig, FIGURES
from naca.reference import NACA0012

foil = NACA4("0012")
A_ref = NACA0012["A"]
L_ref = perimeter_graph_s(foil.dyt_ds, lambda s: -foil.dyt_ds(s), 0, 1, rule="gauss", n=200)

SEED = 20261127
M = 200
sigmas = (1e-4, 1e-3, 1e-2)
b_a = 1.0
## b_a : 적분 구간 길이 b - a (시위 1)


def surfaces(X, Y, m):  # X, Y (ndarray, polygon), m (int, points per surface) -> tuple of two (X, Y) open curves
    """Split the CCW polygon of NACA4.polygon(m) into its two surfaces, each nose -> tail.

    polygon = lower nose->tail (m points), then upper tail->nose without the shared tail/nose points.
    """
    lower = X[:m], Y[:m]
    upper = (np.concatenate([[X[0]], X[m:][::-1], [X[m - 1]]]),
             np.concatenate([[Y[0]], Y[m:][::-1], [Y[m - 1]]]))
    ## upper : 앞전(공유점) + 윗면 내부점(뒤집어서 앞전→뒷전) + 뒷전(공유점) — 공유점의 잡음도 같은 값
    return lower, upper


def spline_length(X, Y, n):  # n (int, number of intervals per surface) -> float
    return sum(perimeter_spline(*s) for s in surfaces(X, Y, n + 1))
    ## surfaces 의 인자는 면당 점 개수 → n 구간이면 n + 1


def noise_study(n, sigma, with_spline):  # n (int), sigma (float), with_spline (bool) -> dict of arrays
    """M noisy realisations of the outline with n intervals (n + 1 points) per surface.

    Returns per-realisation A, L_poly, (L_spline).
    """
    X, Y = foil.polygon(n + 1, "uniform")
    ## NACA4.polygon 의 인자는 점 개수 → n 구간이면 n + 1 (E11 과 같은 n)
    rng = np.random.default_rng([SEED, n, int(round(-np.log10(sigma)))])
    ## 시드 고정: (SEED, n, sigma) 마다 독립된 흐름 — 다시 돌려도 같은 결과
    out = {"A": [], "L_poly": [], "L_spline": []}
    for _ in range(M):
        Yn = Y + sigma * rng.standard_normal(Y.size)
        ## Yn : 세로 좌표에만 잡음 (Readme: "to the ordinates"), 넓이·둘레가 같은 Yn 을 씀
        poly = props_polygon(X, Yn)
        out["A"].append(poly["A"])
        out["L_poly"].append(poly["L"])
        if with_spline:
            out["L_spline"].append(spline_length(X, Yn, n))
    return {k: np.asarray(v) for k, v in out.items() if v}


def predictions(n, sigma):  # -> dict
    """Section 1.5 predictions for the two-surface outline (each surface contributes once)."""
    h = b_a / n
    X, _ = foil.polygon(n + 1, "uniform")
    c = (np.roll(X, 1) - np.roll(X, -1)) / 2
    ## shoelace A = sum_i y_i (x_{i-1} - x_{i+1}) / 2 → 잡음에 대해 선형, 계수 c_i
    return dict(
        A_std_readme=sigma * np.sqrt(2 * h * b_a),
        ## Readme: 면 하나당 sigma sqrt(h (b-a)), 두 면은 독립 → sqrt(2) 배
        A_std_exact=sigma * np.sqrt(np.sum(c * c)),
        ## 정확한 선형 오차 전파: std = sigma sqrt(sum c_i^2)
        L_bias=2 * b_a * sigma**2 / h**2,
        ## Readme: 면 하나당 (b-a) sigma^2 / h^2 (sigma << h 일 때의 전개), 두 면
        sigma_over_h=sigma / h,
    )


# --------------------------------------------------------------------------
# Table: n = 80, 320
# --------------------------------------------------------------------------
clean = {}
rows = []
print(f"M = {M} realisations, seed {SEED}, uniform spacing\n")
hdr = (f"{'n':>4} {'sigma':>7} {'sigma/h':>7} | {'A shift':>10} {'A std':>9} {'pred std':>9} | "
       f"{'L_poly bias':>11} {'pred bias':>9} {'L_poly std':>10} | {'L_spl bias':>10} {'L_spl std':>9}")
print(hdr)
print("-" * len(hdr))
for n in (80, 320):
    X, Y = foil.polygon(n + 1, "uniform")
    poly0 = props_polygon(X, Y)
    clean[n] = dict(A=poly0["A"], L_poly=poly0["L"], L_spline=spline_length(X, Y, n))
    ## clean : 잡음 없는 같은 n 의 값 → 편향 = 평균(잡음) - clean (이산화 오차와 분리)
    for sigma in sigmas:
        r = noise_study(n, sigma, with_spline=True)
        pr = predictions(n, sigma)
        row = dict(n=n, sigma=sigma, s_h=pr["sigma_over_h"],
                   A_mean=np.mean(r["A"]) - clean[n]["A"], A_std=np.std(r["A"], ddof=1), A_pred=pr["A_std_exact"],
                   Lp_bias=np.mean(r["L_poly"]) - clean[n]["L_poly"], Lp_pred=pr["L_bias"],
                   Lp_std=np.std(r["L_poly"], ddof=1),
                   Ls_bias=np.mean(r["L_spline"]) - clean[n]["L_spline"], Ls_std=np.std(r["L_spline"], ddof=1))
        rows.append(row)
        print(f"{n:4d} {sigma:7.0e} {row['s_h']:7.2f} | {row['A_mean']:10.1e} {row['A_std']:9.1e} {row['A_pred']:9.1e} | "
              f"{row['Lp_bias']:11.2e} {row['Lp_pred']:9.2e} {row['Lp_std']:10.1e} | "
              f"{row['Ls_bias']:10.2e} {row['Ls_std']:9.1e}")

print(f"""
  noise-free values: n=80  A err {clean[80]['A'] - A_ref:.1e}, L_poly err {clean[80]['L_poly'] - L_ref:.1e}, L_spline err {clean[80]['L_spline'] - L_ref:.1e}
                     n=320 A err {clean[320]['A'] - A_ref:.1e}, L_poly err {clean[320]['L_poly'] - L_ref:.1e}, L_spline err {clean[320]['L_spline'] - L_ref:.1e}
  A shift    : mean(A) - A(noise-free polygon); consistent with 0 when |shift| < 3 std / sqrt(M)
               (the discretisation error of the polygon itself is listed above, separately)
  pred std   : sigma sqrt(sum c_i^2) (exact for the shoelace); Readme's sigma sqrt(h(b-a)) per surface gives
               {predictions(80, 1e-3)['A_std_readme']:.2e} (n=80, sigma=1e-3) — the same thing to leading order
  pred bias  : 2 (b-a) sigma^2 / h^2, valid for sigma << h; for sigma/h ~ 1 the bias grows only like sigma/h
  L_spl      : spline arc length of the same noisy points — interpolation follows the noise, bias is not removed""")

with open(FIGURES / "Table_E12.tex", "w") as f:
    f.write("% E12 noise study, generated by analysis/E12.py\n")
    f.write("\\begin{tabular}{rrr|rrr|rrr|rr}\n\\hline\n")
    f.write("$n$ & $\\sigma$ & $\\sigma/h$ & mean $A$ shift & std $A$ & pred. std & "
            "bias $L_\\mathrm{poly}$ & pred. bias & std $L_\\mathrm{poly}$ & bias $L_\\mathrm{spl}$ & std $L_\\mathrm{spl}$ \\\\\n\\hline\n")
    for r in rows:
        f.write(f"{r['n']} & {r['sigma']:.0e} & {r['s_h']:.2f} & {r['A_mean']:.1e} & {r['A_std']:.1e} & {r['A_pred']:.1e} & "
                f"{r['Lp_bias']:.2e} & {r['Lp_pred']:.2e} & {r['Lp_std']:.1e} & {r['Ls_bias']:.2e} & {r['Ls_std']:.1e} \\\\\n")
    f.write("\\hline\n\\end{tabular}\n")
print(f"saved {(FIGURES / 'Table_E12.tex').relative_to(FIGURES.parent)}")


# --------------------------------------------------------------------------
# Figure: trend in n (polygon only, same M and seeds)
# --------------------------------------------------------------------------
ns = np.array([20, 40, 80, 160, 320, 640])
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))

for k, sigma in enumerate(sigmas):
    stats = [noise_study(n, sigma, with_spline=False) for n in ns]
    A_std = np.array([np.std(s["A"], ddof=1) for s in stats])
    X0 = [props_polygon(*foil.polygon(n + 1, "uniform"))["L"] for n in ns]
    L_bias = np.array([np.mean(s["L_poly"]) - x0 for s, x0 in zip(stats, X0)])
    pr = [predictions(n, sigma) for n in ns]
    color = f"C{k}"
    plot_loglog(ax[0], ns, A_std, f"σ = {sigma:g}", fmt="o", color=color)
    plot_loglog(ax[0], ns, [p["A_std_exact"] for p in pr], "", fmt="-", color=color, alpha=0.6)
    plot_loglog(ax[1], ns, L_bias, f"σ = {sigma:g}", fmt="o", color=color)
    plot_loglog(ax[1], ns, [p["L_bias"] for p in pr], "", fmt="-", color=color, alpha=0.6)

for a in ax:
    a.plot([], [], "k-", alpha=0.6, label="prediction (Section 1.5)")
style_axes(ax[0], "intervals per surface n", "std of area error (chord² units)",
           "(a) area: noise averages out, std ∝ n^-1/2")
style_axes(ax[1], "intervals per surface n", "mean perimeter bias (chord units)",
           "(b) perimeter: bias grows ∝ n² (σ ≪ h)")
for a in ax:
    handles, labels = a.get_legend_handles_labels()
    keep = [i for i, l in enumerate(labels) if l]
    a.legend([handles[i] for i in keep], [labels[i] for i in keep], fontsize="small")
## 예측선(빈 라벨)은 범례에서 빼고, 공통 "prediction" 항목 하나만 남김

savefig(fig, "Figure_E12.pdf")
