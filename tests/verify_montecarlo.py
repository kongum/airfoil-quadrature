"""E7 verification.   Run: python -m tests.verify_montecarlo

1. point_in_polygon on a square: random points against the exact rule 0 < x < 1, 0 < y < 1
2. point_in_polygon on a non-convex polygon: an L-shape against the exact rule
3. hit_or_miss on the unit square (exact area 1), M repetitions: empirical RMS vs eq. (12), 95 % coverage
4. hit_or_miss with a seeded generator, M repetitions: empirical RMS vs eq. (12), 95 % coverage,
   N^-1/2 slope, reproducibility with the same seed
5. stratified variant: empirical RMS and 95 % coverage
"""
import numpy as np

from naca.montecarlo import point_in_polygon, hit_or_miss, hit_or_miss_stratified, repeat
from naca.geometry import props_polygon
from naca.shapes import NACA4
from naca.study import fit_slope

SEED = 20040609
rng0 = np.random.default_rng(SEED)
M = 200  ## 실험마다 반복 횟수 (3, 4, 5번 섹션 공통)


def compare(name, got, want):  # name (str), got, want (bool arrays) -> None
    bad = np.count_nonzero(got != want)
    print(f"  {name:<44} {got.size:6d} points   mismatches {bad}   {'OK' if bad == 0 else 'FAIL'}")


# ---------- 1. Square ----------
## 반시계 방향 단위 정사각형 (0,0) (1,0) (1,1) (0,1)
print("1. Unit square (CCW)")
SX, SY = np.array([0.0, 1, 1, 0]), np.array([0.0, 0, 1, 1])

px, py = rng0.uniform(-0.5, 1.5, 20000), rng0.uniform(-0.5, 1.5, 20000)
exact = (px > 0) & (px < 1) & (py > 0) & (py < 1)
compare("random points vs 0<x<1, 0<y<1", point_in_polygon(px, py, SX, SY), exact)


# ---------- 2. Non-convex polygon ----------
print("\n2. Non-convex polygon")
## L 자 모양: [0,2]x[0,1] ∪ [0,1]x[1,2]  (오목한 꼭짓점 (1,1))
LX = np.array([0.0, 2, 2, 1, 1, 0])
LY = np.array([0.0, 0, 1, 1, 2, 2])
px, py = rng0.uniform(-0.5, 2.5, 30000), rng0.uniform(-0.5, 2.5, 30000)
exact_L = (((px > 0) & (px < 2) & (py > 0) & (py < 1)) |
           ((px > 0) & (px < 1) & (py > 0) & (py < 2)))
compare("L-shape vs exact rule", point_in_polygon(px, py, LX, LY), exact_L)


# ---------- 3. Hit-or-miss on the square ----------
## 정답을 아는 영역: 단위 정사각형 (넓이 = 1)
## 상자를 딱 맞게 잡으면 모든 점이 안에 들어가 p = 1, 분산 0이 되므로 [-0.5, 1.5]^2 로 넓게 잡음
print("\n3. Hit-or-miss on the unit square (exact area 1, box [-0.5, 1.5]^2)")
sq_box = (-0.5, 1.5, -0.5, 1.5)
sq_A_box = (sq_box[1] - sq_box[0]) * (sq_box[3] - sq_box[2])
sq_p = 1.0 / sq_A_box
print(f"  exact area 1,  A_box {sq_A_box:.1f},  p = A / A_box = {sq_p:.3f}")
print(f"  {'N':>7} {'RMS (M=' + str(M) + ')':>13} {'eq. (12)':>10} {'ratio':>6} {'coverage':>9}")
for N in [1_000, 4_000, 16_000, 64_000]:
    rms, cov = repeat(lambda rng: hit_or_miss(SX, SY, N, rng, box=sq_box), M, [SEED, int(N), 3], 1.0)
    theory = np.sqrt(sq_p * (1 - sq_p) / N) * sq_A_box
    print(f"  {N:7d} {rms:13.3e} {theory:10.3e} {rms / theory:6.2f} {cov:9.3f}")


# ---------- 4. Hit-or-miss ----------
## 정답을 아는 영역: NACA 2412 다각형 (넓이 = shoelace, 다각형 자체에 대해서는 정확)
print("\n4. Hit-or-miss on the NACA 2412 polygon (100 points per surface, tight box)")
X, Y = NACA4("2412").polygon(100, "cosine")
A = props_polygon(X, Y)["A"]
A_box = (X.max() - X.min()) * (Y.max() - Y.min())
p = A / A_box

print(f"  exact polygon area {A:.8f},  A_box {A_box:.6f},  p = A / A_box = {p:.3f}")
print(f"  {'N':>7} {'RMS (M=' + str(M) + ')':>13} {'eq. (12)':>10} {'ratio':>6} {'coverage':>9}")
Ns = np.array([1_000, 4_000, 16_000, 64_000])
rms_all = []
for N in Ns:
    rms, cov = repeat(lambda rng: hit_or_miss(X, Y, N, rng), M, [SEED, int(N)], A)
    theory = np.sqrt(p * (1 - p) / N) * A_box
    rms_all.append(rms)
    print(f"  {N:7d} {rms:13.3e} {theory:10.3e} {rms / theory:6.2f} {cov:9.3f}")
band = 1.96 * np.sqrt(0.95 * 0.05 / M)
print(f"  RMS slope {fit_slope(Ns, rms_all):.3f}  (predicted -0.5);  RMS / eq. (12) should be ≈ 1")
print(f"  coverage should lie in 0.95 ± {band:.3f} (binomial 95 % band for M = {M})")

# check reproducibility
a1 = hit_or_miss(X, Y, 5000, np.random.default_rng(123))[0]
a2 = hit_or_miss(X, Y, 5000, np.random.default_rng(123))[0]
a3 = hit_or_miss(X, Y, 5000, np.random.default_rng(124))[0]
print(f"  reproducibility: same seed {a1 == a2},  different seed differs {a1 != a3}")


# ---------- 5. Stratified ----------
print("\n5. Stratified hit-or-miss, K = 100 cells (10 x 10), tight box")
print(f"  {'N':>7} {'RMS plain':>10} {'RMS strat.':>11} {'coverage':>9}")
for N, rms_plain in zip(Ns, rms_all):
    rms_s, cov_s = repeat(lambda rng: hit_or_miss_stratified(X, Y, N, 100, rng), M, [SEED, int(N), 2], A)
    print(f"  {N:7d} {rms_plain:10.3e} {rms_s:11.3e} {cov_s:9.3f}")
