"""E6 verification: graph form vs closed form on NACA 0012 and the ellipse.

Run: python -m tests.verify_geometry
"""
import numpy as np

from naca.shapes import NACA4, Ellipse
from naca.geometry import (area_graph, centroid_graph, second_moments_graph,
                           perimeter_graph_s, props_closed, props_polygon)
from naca.reference import NACA0012, ELLIPSE


def check(name, value, exact):  # name (str), value (float), exact (float) -> None
    if exact == 0:
        print(f"  {name:>6} = {value: .3e}   (exact 0)")
    else:
        print(f"  {name:>6} = {value:.12g}   ref {exact:.6g}   rel.err {abs(value - exact) / abs(exact):.1e}")


def check_dict(d, ref):  # d (dict), ref (dict) -> None
    for k, v in ref.items():
        if k in d:
            check(k, d[k], v)


def graph_props(yu, yl, a, b, **kw):  # yu (callable), yl (callable), a (float), b (float), **kw (dict) -> dict
    A = area_graph(yu, yl, a, b, **kw)
    xbar, ybar = centroid_graph(yu, yl, a, b, **kw)
    Ix, Iy = second_moments_graph(yu, yl, a, b, **kw)
    return dict(A=A, xbar=xbar, ybar=ybar, Ix=Ix, Iy=Iy, Iyc=Iy - A * xbar ** 2)


RULES = [("trapezoid", 512), ("simpson", 512), ("romberg", 10), ("adaptive", None), ("gauss", 20)]
## n : trapezoid·simpson = 소구간 수, romberg = 행(level) 수, adaptive = 사용 안 함(tol로 제어), gauss = Gauss 점 개수

# ---------- 1. NACA 0012, graph form ----------
foil = NACA4("0012")
yu = lambda x: foil.upper(x)[1]
yl = lambda x: foil.lower(x)[1]

print("1. NACA 0012 (graph form)")
for rule, n in RULES:
    L = perimeter_graph_s(foil.dyt_ds, lambda s: -foil.dyt_ds(s), 0, 1, rule=rule, n=n)
    print(f"\n [{rule}, n={n}]")
    check("L", L, NACA0012["L"])
    for sub in (False, True):
        print(f"  x = s^2 : {sub}")
        check_dict(graph_props(yu, yl, 0, 1, rule=rule, n=n, subst=sub), NACA0012)

# ---------- 2. Ellipse, graph form ----------
ell = Ellipse(1.0, 0.5)
eu = lambda x: ell.upper(x)[1]
el = lambda x: ell.lower(x)[1]

print("\n2. Ellipse a = 1, b = 0.5 (graph form)")
for rule, n in RULES:
    print(f"\n [{rule}, n={n}]")
    check_dict(graph_props(eu, el, -1, 1, rule=rule, n=n), ELLIPSE)

# ---------- 3. NACA 0012, closed curve in phi ----------
print("\n3. NACA 0012 closed curve, periodic trapezoid in phi")
for N in (64, 256, 1024):
    print(f"\n [N = {N}]")
    check_dict(props_closed(foil, N), NACA0012)

# ---------- 4. Ellipse, closed curve in phi ----------
print("\n4. Ellipse closed curve, periodic trapezoid in phi")
for N in (8, 16, 32, 64):
    print(f"\n [N = {N}]")
    check_dict(props_closed(ell, N), ELLIPSE)




print("\n5. Polygon (shoelace) formulas — exact on polygons, O(n^-2) towards smooth curves")
sq = props_polygon(np.array([0.0, 2, 2, 0]), np.array([0.0, 0, 1, 1]))
print("  rectangle [0,2]x[0,1] (exact A 2, L 6, xbar 1, ybar 0.5, Ix 2/3, Iy 8/3):")
check_dict(sq, dict(A=2.0, L=6.0, xbar=1.0, ybar=0.5, Ix=2 / 3, Iy=8 / 3))
cw = props_polygon(np.array([0.0, 0, 2, 2]), np.array([0.0, 1, 1, 0]))
print(f"  same rectangle clockwise: A = {cw['A']}  (negative = clockwise, Readme §4)")
for n in (64, 256, 1024):
    print(f"\n [ellipse polygon, n = {n}]")
    check_dict(props_polygon(*ell.polygon(n)), ELLIPSE)
for n in (80, 320):
    print(f"\n [NACA 0012 polygon, n = {n} per surface, cosine]")
    check_dict(props_polygon(*foil.polygon(n, "cosine")), NACA0012)
