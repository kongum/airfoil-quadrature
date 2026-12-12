"""E5 verification.   Run: python -m tests.verify_quadrature

1. every rule on ∫_0^1 e^x dx = e - 1
2. Gauss–Legendre nodes/weights against a published table
   (Abramowitz & Stegun, Handbook of Mathematical Functions, Table 25.4)
3. Gauss–Legendre exactness for polynomials of degree 2n - 1
"""

import numpy as np
from naca.quadrature import (trapezoid, simpson, romberg, adaptive_simpson, gauss_legendre,
                             trapezoid_data, simpson_data, gauss_nodes)
from naca.study import Counter
from naca.spline import spline_quadrature
## 스플라인 적분 (아직 미구현 → "not implemented"로 표시됨)

exact = np.e - 1

def report(name, fn):  # name (str), fn (callable: Counter -> float) -> None
    f = Counter(np.exp)

    try:
        v = fn(f)
    except NotImplementedError as e:
        print(f"  {name:<28} not implemented ({e})")
        return
    
    print(f"  {name:<28} {v:.15f}   err {abs(v - exact):.2e}   evals {f.n}")


# ---------- 1. Every rule on e^x ----------
print("∫_0^1 e^x dx")
report("trapezoid n=100", lambda f: trapezoid(f, 0, 1, 100))
report("simpson n=10", lambda f: simpson(f, 0, 1, 10))
report("romberg 6 levels", lambda f: romberg(f, 0, 1, 6))
report("adaptive simpson tol=1e-12", lambda f: adaptive_simpson(f, 0, 1, 1e-12))
report("gauss-legendre n=5", lambda f: gauss_legendre(f, 0, 1, 5))

# data form on non-uniform nodes (cosine spacing) — Simpson must still be 4th order
## ---- 데이터형: 간격이 고르지 않은 점(코사인 간격)에서도 동작하는지 -----------------------
x = (1 - np.cos(np.linspace(0, np.pi, 21))) / 2
## x : [0, 1]의 코사인 간격 21개 점 (양 끝에 점이 몰림)
report("trapezoid_data cosine 21", lambda f: trapezoid_data(x, f(x)))
report("simpson_data cosine 21", lambda f: simpson_data(x, f(x)))
## 비균일 Simpson이 사다리꼴보다 훨씬 정확해야 정상 (비균일 3점 공식이 맞게 구현되었는지 확인)
report("spline_quadrature 21", lambda f: spline_quadrature(x, f(x)))
## 스플라인 적분 (미구현)

# ---------- 2. Gauss–Legendre nodes vs published table ----------
# Abramowitz & Stegun Table 25.4: nonnegative nodes x_k and weights w_k on [-1, 1]
## 공개된 표의 값 (음수 노드는 대칭이라 생략): n -> ([0 이상 노드], [가중치])
TABLE = {
    2: ([0.5773502691896257],
        [1.0]),
    3: ([0.0, 0.7745966692414834],
        [0.8888888888888889, 0.5555555555555556]),
    4: ([0.3399810435848563, 0.8611363115940526],
        [0.6521451548625461, 0.3478548451374538]),
    5: ([0.0, 0.5384693101056831, 0.9061798459386640],
        [0.5688888888888889, 0.4786286704993665, 0.2369268850561891]),
}
## TABLE : 점 개수 n → (노드 리스트, 가중치 리스트). 예: n = 2이면 노드 ±1/√3, 가중치 1

print("\nGauss–Legendre nodes vs published table (Abramowitz & Stegun 25.4)")
for n, (x_tab, w_tab) in TABLE.items():
    ## .items() : (키, 값) 쌍을 차례로 꺼냄 → n과 (x_tab, w_tab)로 바로 풀어 받음
    xg, wg = gauss_nodes(n)
    ## xg, wg : 직접 구현한 Newton 반복으로 구한 노드와 가중치 (오름차순)
    keep = xg >= -1e-14
    ## keep : 0 이상인 노드만 (표가 대칭의 절반만 싣기 때문). -1e-14 : 0인 노드가 -1e-17처럼 나와도 포함
    ex = np.max(np.abs(xg[keep] - x_tab))
    ## ex : 노드 오차의 최댓값
    ew = np.max(np.abs(wg[keep] - w_tab))
    ## ew : 가중치 오차의 최댓값
    sym = np.max(np.abs(xg + xg[::-1]))
    ## sym : 노드가 0에 대해 대칭인지 (x_k = -x_{n+1-k}). xg[::-1]은 xg를 뒤집은 배열
    print(f"  n={n}  max|node - table| {ex:.1e}   max|weight - table| {ew:.1e}   "
          f"symmetry {sym:.1e}   sum(w) - 2 {wg.sum() - 2:.1e}")
    ## sum(w) - 2 : 가중치 합은 [-1, 1]의 길이 2여야 함 (상수 1을 정확히 적분)

# ---------- 3. Exactness for polynomials up to degree 2n - 1 ----------
## ---- 3. n점 Gauss는 2n-1차 다항식까지 정확해야 함 ------------------------------------
print("\nGauss–Legendre exactness: ∫_0^1 x^d dx = 1/(d+1)")
for n in (2, 3, 5, 10):
    d = 2 * n - 1
    ## d : n점 Gauss가 정확해야 하는 최고 차수
    err_ok = abs(gauss_legendre(lambda t: t ** d, 0, 1, n) - 1 / (d + 1))
    ## err_ok : 2n-1차 다항식의 오차 → 반올림 수준(~1e-16)이어야 함
    err_next = abs(gauss_legendre(lambda t: t ** (d + 1), 0, 1, n) - 1 / (d + 2))
    ## err_next : 한 차수 높은 2n차 다항식의 오차 → 0이 아니어야 정상 (정확도의 한계 확인)
    print(f"  n={n:2d}  degree {d:2d}: err {err_ok:.1e}   degree {d + 1:2d}: err {err_next:.1e}")
    ## {n:2d} : 정수를 2칸 너비로 출력
