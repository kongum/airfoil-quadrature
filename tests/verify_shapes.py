"""E4 verification: outline generators.   Run: python -m tests.verify_shapes

1. NACA four-digit functions yt, yc, upper / lower (eqs. (1)-(3)) on NACA 0012 and NACA 2412
2. point samples with uniform or cosine spacing, n points per surface, CCW closed polygon
3. ellipse as a function of phi and as a polygon
4. plot of NACA 0012, NACA 2412 and the ellipse -> figures/Figure_E04.pdf
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from naca.shapes import NACA4, Ellipse


def check(name, err, tol=1e-12):  # name (str), err (float), tol (float) -> None
    print(f"  {name:<52} max err {err:.1e}   {'OK' if err <= tol else 'FAIL'}")


def signed_area(X, Y):  # X, Y (ndarray, polygon vertices) -> float, > 0 for CCW
    return 0.5 * np.sum(X * np.roll(Y, -1) - np.roll(X, -1) * Y)


x = np.linspace(0.0, 1.0, 1001)

# ---------- 1. NACA functions ----------
print("1. NACA functions yt, yc, upper, lower")
for code in ("0012", "2412"):
    foil = NACA4(code)
    print(f" NACA {code}  (m = {foil.m}, p = {foil.p}, t = {foil.t})")
    yt, yc = foil.yt(x), foil.yc(x)
    check("yt(0) = 0, yt(1) = 0 (closed trailing edge)", max(abs(yt[0]), abs(yt[-1])))
    check("max thickness 2 max(yt) = t", abs(2 * yt.max() - foil.t), 1e-4)
    if foil.symmetric:
        check("yc = 0", np.max(np.abs(yc)))
    else:
        check("yc(0) = 0, yc(1) = 0, yc(p) = m", max(abs(yc[0]), abs(yc[-1]), abs(foil.yc(foil.p) - foil.m)))
    (xu, yu), (xl, yl) = foil.upper(x), foil.lower(x)
    ## 식 (3): 윗면과 아랫면의 중점 = 캠버선 (x, yc), 두 점 사이 거리 = 2 yt
    check("midpoint of upper / lower = (x, yc)", max(np.max(np.abs((xu + xl) / 2 - x)),
                                                  np.max(np.abs((yu + yl) / 2 - yc))))
    check("distance upper - lower = 2 yt", np.max(np.abs(np.hypot(xu - xl, yu - yl) - 2 * yt)))

# ---------- 2. Point samples ----------
print("\n2. Point samples: n points per surface, CCW closed polygon")
n = 21
spacings = {"uniform": np.linspace(0.0, 1.0, n),
            "cosine": 0.5 * (1 - np.cos(np.linspace(0.0, np.pi, n)))}
for code in ("0012", "2412"):
    foil = NACA4(code)
    for spacing, xs in spacings.items():
        X, Y = foil.polygon(n, spacing)
        print(f" NACA {code}, {spacing}:  {X.size} vertices (2n - 2 = {2 * n - 2}),  "
              f"signed area {signed_area(X, Y):+.6f}  {'CCW OK' if signed_area(X, Y) > 0 else 'FAIL'}")
        ## 아랫면 n개 = lower(xs), 이어서 윗면 = upper(xs) 를 꼬리 -> 코 순서로 (공유하는 꼬리 / 코 점 제외)
        xl, yl = foil.lower(xs)
        xu, yu = foil.upper(xs[-2:0:-1])
        check("vertices = lower(x) then upper(x) reversed", max(np.max(np.abs(X - np.concatenate([xl, xu]))),
                                                                np.max(np.abs(Y - np.concatenate([yl, yu])))))

# ---------- 3. Ellipse ----------
print("\n3. Ellipse (a = 1, b = 1/2)")
ell = Ellipse(1.0, 0.5)
phi = np.linspace(0.0, 2 * np.pi, 1001)
ex, ey = ell.point(phi)
check("point(phi) on (x/a)^2 + (y/b)^2 = 1", np.max(np.abs((ex / ell.a) ** 2 + (ey / ell.b) ** 2 - 1)))
X, Y = ell.polygon(64)
print(f"  polygon(64): {X.size} vertices,  signed area {signed_area(X, Y):+.6f}  "
      f"{'CCW OK' if signed_area(X, Y) > 0 else 'FAIL'}")

# ---------- 4. Plot ----------
fig, axes = plt.subplots(3, 1, figsize=(7, 8))
for ax, code in zip(axes[:2], ("0012", "2412")):
    foil = NACA4(code)
    X, Y = foil.polygon(41, "cosine")
    ax.plot(np.append(X, X[0]), np.append(Y, Y[0]), "-o", ms=2)
    ax.plot(x, foil.yc(x), "--", lw=0.8, label="camber line")
    ax.set_title(f"NACA {code}")
    ax.legend()
X, Y = ell.polygon(64)
axes[2].plot(np.append(X, X[0]), np.append(Y, Y[0]), "-o", ms=2)
axes[2].set_title("Ellipse a = 1, b = 1/2")
for ax in axes:
    ax.set_aspect("equal")
fig.tight_layout()
fig.savefig("figures/Figure_E04.pdf")
print("\n4. Plot saved: figures/Figure_E04.pdf")
