import numpy as np
import sys
sys.setrecursionlimit(10000)

def verification(xi, fi):
    if xi.shape != fi.shape or xi.size < 2: # .shape : return tuple, .size : return int
        raise ValueError("xi and fi must have the same length >= 2")

def function_to_table(f, a, b, n):
    if callable(f):
        if a is None or b is None or n is None:
            raise ValueError("callable input requires a, b, n")
        if n < 1:
            raise ValueError("n must be >= 1")
        h = (b - a) / n
        x = a + h * np.arange(n + 1)
        y = np.array([f(xi) for xi in x], dtype=float)

        return x, y

def composite_trapezoid(xi, fi):
    xi = np.asarray(xi, dtype=float)
    fi = np.asarray(fi, dtype=float)
    verification(xi, fi)
    
    order = np.argsort(xi) 
    xi, fi = xi[order], fi[order] # Fancy indexing
    dx = np.diff(xi)
    return float(np.sum(dx * (fi[:-1] + fi[1:]) / 2))

def composite_simpson(xi, fi):
    xi = np.asarray(xi, dtype=float)
    fi = np.asarray(fi, dtype=float)
    verification(xi, fi)
    order = np.argsort(xi)
    xi, fi = xi[order], fi[order] 
    dx = np.diff(xi)

    if len(xi) % 2 == 0:
        print(False)
        raise ValueError("number of interval must be even")

    res = 0
    for i in range(2, len(xi), 2):
        h = (dx[i - 2] + dx[i - 1]) / 2
        res += h * (fi[i - 2] + 4 * fi[i - 1] + fi[i]) / 3

    return res

def adaptive_simpson(f, a, b, tol, s, depth):
    m = (a + b) / 2; l = (a + m) / 2; r = (m + b) / 2
    sl = (m - a) * (f(a) + 4 * f(l) + f(m)) / 6
    sr = (b - m) * (f(m) + 4 * f(r) + f(b)) / 6

    if abs(sl + sr - s) < 10 * tol:
        return sl + sr
    
    return adaptive_simpson(f, a, m, tol / 2, sl, depth + 1) + adaptive_simpson(f, m, b, tol / 2, sr, depth + 1)

def romberg(f, a, b, maxN, tol):
    h = b - a
    R = np.zeros((maxN + 1, maxN + 1))
    R[1, 1] = h * (f(a) + f(b)) / 2

    for i in range(2, maxN + 1):
        h = h / 2
        R[i, 1] = R[i - 1, 1] / 2
        for j in range(1, 2 ** (i - 2) + 1):
            R[i, 1] += h * f(a + (2 * j - 1) * h)

        for j in range(2, i + 1):
            R[i, j] = R[i, j - 1] + (R[i, j - 1] - R[i - 1, j - 1]) / (4 ** (j - 1) - 1)

        if i >= 4 and abs(R[i, i] - R[i - 1, i - 1]) < tol:   # min. 4 levels before convergence check
            return R[i, i]
    return R[i, i]

if __name__ == "__main__":
    exact = np.e - 1

    resTrapezoid = composite_trapezoid(*function_to_table(np.exp, 0, 1, 100))
    resSimpson = composite_simpson(*function_to_table(np.exp, 0, 1, 10))
    resAdpativeSimpson = adaptive_simpson(np.exp, 0, 1, 1e-15, 0, 0)
    resRomberg = romberg(np.exp, 0, 1, 11, 1e-10)

    print(resTrapezoid, abs(exact - resTrapezoid))
    print(resSimpson, abs(exact - resSimpson))
    print(resAdpativeSimpson, abs(exact - resAdpativeSimpson))
    print(resRomberg, abs(exact - resRomberg))
   
