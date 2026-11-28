import numpy as np
from E5 import function_to_table, composite_trapezoid, composite_simpson, adaptive_simpson, romberg

def riemann_integral(g, a, b, n = 100, tol = 1e-10, rule = "trapezoid", substitutionFlag = False):
    if substitutionFlag:
        if a < 0:
            raise ValueError("substituion x = s^2 needs a >= 0")
        tmpg = g
        g = lambda s: tmpg(s * s) * 2 * s
        a = np.sqrt(a); b = np.sqrt(b)

    if rule == "trapezoid": 
        return composite_trapezoid(*function_to_table(g, a, b, n))
    if rule == "simpson":
        return composite_simpson(*function_to_table(g, a, b, n))
    if rule == "romberg":
        return romberg(g, a, b, n, tol)
    if rule == "adaptive":
        return adaptive_simpson(g, a, b, tol, 0, 0)   # E5 signature: (f, a, b, tol, s, depth)
    
    raise ValueError(f"unknown rule: {rule}")

def area(yu, yl, a, b, **kwargs):
    A = riemann_integral(lambda x: yu(x) - yl(x), a, b, **kwargs)

    return A

def centroid(yu, yl, a, b, **kwargs):
    A = riemann_integral(lambda x: yu(x) - yl(x), a, b, **kwargs)
    Cx = riemann_integral(lambda x: x * (yu(x) - yl(x)), a, b, **kwargs) / A
    Cy = riemann_integral(lambda x: yu(x) ** 2 - yl(x) ** 2, a, b, **kwargs) / (2 * A)

    return Cx, Cy

def second_moment(yu, yl, a, b, **kwargs):
    A = riemann_integral(lambda x: yu(x) - yl(x), a, b, **kwargs)
    Mx = riemann_integral(lambda x: yu(x) ** 3 - yl(x) ** 3, a, b, **kwargs) / 3
    My = riemann_integral(lambda x: x * x * (yu(x) - yl(x)), a, b, **kwargs)

    return Mx, My

def perimeter(dyu, dyl, a, b, **kwargs):
    if a < 0:
        raise ValueError("substitution x = s^2 needs a >= 0")
    g = lambda s: np.sqrt(4 * s * s + dyu(s) ** 2) + np.sqrt(4 * s * s + dyl(s) ** 2)

    return riemann_integral(g, np.sqrt(a), np.sqrt(b), **kwargs)   # already in s -> no substitutionFlag

def closed_curve(x_theta, d_x_theta, y_theta, d_y_theta, **kwargs):
    g_a = lambda t : (x_theta(t) * d_y_theta(t) - d_x_theta(t) * y_theta(t)) 
    g_l = lambda t : np.sqrt(d_x_theta(t) ** 2 + d_y_theta(t) ** 2)          # arc length
    g_cx = lambda t : ((x_theta(t) ** 2) * d_y_theta(t)) 
    g_cy = lambda t : ((y_theta(t) ** 2) * d_x_theta(t))
    g_ix = lambda t : ((y_theta(t) ** 3) * d_x_theta(t))
    g_iy = lambda t : ((x_theta(t) ** 3) * d_y_theta(t))

    A = riemann_integral(g_a, 0, np.pi * 2, **kwargs) / 2
    L = riemann_integral(g_l, 0, np.pi * 2, **kwargs)
    C_x = riemann_integral(g_cx, 0, np.pi * 2, **kwargs) / (2 * A)
    C_y = riemann_integral(g_cy, 0, np.pi * 2, **kwargs) / (2 * A) * (-1)
    I_x = riemann_integral(g_ix, 0, np.pi * 2, **kwargs) / (-3)
    I_y = riemann_integral(g_iy, 0, np.pi * 2, **kwargs) / 3
    I_yc = I_y - A * (C_x ** 2)

    return A, L, C_x, C_y, I_x, I_y, I_yc

def sign(x):
    # -1 on [0, pi), +1 on [pi, 2pi); mod 2pi -> theta = 2pi is treated like 0, works on arrays
    return np.where(np.mod(x, 2 * np.pi) < np.pi, -1.0, 1.0)



if __name__ == "__main__":
    t = 0.12
    yt = lambda x: 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    yl = lambda x : -yt(x)
    d_yt = lambda s: 5 * t * (0.2969 - 0.2520 * s - 1.4064 * s**3 + 1.7058 * s**5 - 0.8288 * s**7)
    d_yl = lambda s: -d_yt(s)

    u = lambda t : np.sin(t / 2)
    d_u = lambda t : np.cos(t / 2) / 2
    x_theta = lambda t : u(t) ** 2
    d_x_theta = lambda t : 2 * u(t) * d_u(t)

    y_theta = lambda t : sign(t) * yt(x_theta(t))
    d_y_theta = lambda t : sign(t) * d_yt(u(t)) * d_u(t)

    # ================= Verification =================
    # reference values (PDF "Sanity checks")
    ref_NACA0012 = {"area": 0.081706, "per" : 2.039549,"x_bar": 0.41789, "y_bar": 0, "Ix": 6.7770e-5, "Iy": 1.87103e-2, "Iyc": 4.4419e-3}
    ref_ellipse = {"area": 1.5707963, "per" : 4.8442241103, "Ix": 0.0981748}
    

    def check(name, value, exact):
        print(f"  {name:>6} = {value:.10f}   ref {exact:.6g}   rel.err {abs(value - exact) / abs(exact):.1e}")

    # ---------- 1. NACA 0012: every rule, with / without x = s^2 ----------
    print("1. NACA 0012 (graph form)")
    # n: subintervals (trapezoid, simpson) / levels (romberg) / unused (adaptive, uses tol)
    for rule, n in [("trapezoid", 512), ("simpson", 512), ("romberg", 10), ("adaptive", None)]:
        opts = dict(n=n, rule=rule, substitutionFlag=False, tol=1e-10)
        L = perimeter(d_yt, d_yl, 0, 1, **opts)
        print(f"\n [{rule}, {n}]")
        check("L", L, ref_NACA0012["per"])
        
        for sub in [False, True]:
            opts = dict(n=n, rule=rule, substitutionFlag=sub, tol=1e-10)
            A = area(yt, yl, 0, 1, **opts)
            xb, yb = centroid(yt, yl, 0, 1, **opts)
            Ix, Iy = second_moment(yt, yl, 0, 1, **opts)
            Iyc = Iy - A * xb ** 2          # parallel-axis theorem

            label = "tol=1e-10" if rule == "adaptive" else f"n={n}"
            print(f"\n x = s^2 : {sub}")
            check("A", A, ref_NACA0012["area"])
            check("x_bar", xb, ref_NACA0012["x_bar"])
            print(f"  {'y_bar':>6} = {yb:.1e}   (symmetric -> 0)")
            check("Ix", Ix, ref_NACA0012["Ix"])
            check("Iy", Iy, ref_NACA0012["Iy"])
            check("Iy,c", Iyc, ref_NACA0012["Iyc"])

    # ---------- 2. Ellipse a = 1, b = 1/2 (exact values) ----------
    # area = pi ab, centroid (0, 0), Ix = pi a b^3 / 4, Iy = pi a^3 b / 4

    a_e, b_e = 1.0, 0.5
    ye = lambda x: b_e * np.sqrt(np.maximum(1 - (x / a_e) ** 2, 0))
    ye_l = lambda x: -ye(x)
    ref_ellipse["Iy"] = np.pi * a_e ** 3 * b_e / 4

    # (a) graph form on [-1, 1]: A, centroid, Ix, Iy (no substitution: singularity is at x = +-1, not 0)
    print("\n2. Ellipse a = 1, b = 0.5  (a) graph form")
    for rule, n in [("trapezoid", 512), ("simpson", 512), ("romberg", 10), ("adaptive", None)]:
        opts = dict(n=n, rule=rule, tol=1e-10)
        A = area(ye, ye_l, -a_e, a_e, **opts)
        xb, yb = centroid(ye, ye_l, -a_e, a_e, **opts)
        Ix, Iy = second_moment(ye, ye_l, -a_e, a_e, **opts)

        label = "tol=1e-10" if rule == "adaptive" else f"n={n}"
        print(f"\n [{rule}, {label}]")
        check("A", A, ref_ellipse["area"])
        print(f"  {'x_bar':>6} = {xb:.1e}   {'y_bar':>6} = {yb:.1e}   (symmetric -> 0, 0)")
        check("Ix", Ix, ref_ellipse["Ix"])
        check("Iy", Iy, ref_ellipse["Iy"])

    # (b) closed-curve form: x = a cos(phi), y = b sin(phi), CCW, periodic trapezoid
    xe = lambda p: a_e * np.cos(p)
    d_xe = lambda p: -a_e * np.sin(p)
    ye_p = lambda p: b_e * np.sin(p)
    d_ye_p = lambda p: b_e * np.cos(p)

    print("\n2. Ellipse a = 1, b = 0.5  (b) closed curve, periodic trapezoid")
    for N in [8, 16, 32, 64]:
        A, L, xb, yb, Ix, Iy, Iyc = closed_curve(xe, d_xe, ye_p, d_ye_p, n=N, rule="trapezoid")
        print(f"\n [N = {N}]")
        check("A", A, ref_ellipse["area"])
        check("L", L, ref_ellipse["per"])
        print(f"  {'x_bar':>6} = {xb:.1e}   {'y_bar':>6} = {yb:.1e}   (symmetric -> 0, 0)")
        check("Ix", Ix, ref_ellipse["Ix"])
        check("Iy", Iy, ref_ellipse["Iy"])

    # ---------- 3. NACA 0012 closed curve (theta, cosine spacing) ----------
    print("\n3. NACA 0012  closed curve, periodic trapezoid in theta")
    for N in [64, 256, 1024]:
        A, L, xb, yb, Ix, Iy, Iyc = closed_curve(x_theta, d_x_theta, y_theta, d_y_theta, n=N, rule="trapezoid")
        print(f"\n [N = {N}]")
        check("A", A, ref_NACA0012["area"])
        check("L", L, ref_NACA0012["per"])
        check("x_bar", xb, ref_NACA0012["x_bar"])
        print(f"  {'y_bar':>6} = {yb:.1e}   (symmetric -> 0)")
        check("Ix", Ix, ref_NACA0012["Ix"])
        check("Iy", Iy, ref_NACA0012["Iy"])
        check("Iy,c", Iyc, ref_NACA0012["Iyc"])
