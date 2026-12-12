import numpy as np

def point_in_polygon(px, py, X, Y) -> np.ndarray:  # bool array, same shape as px
    px, py = np.asarray(px, dtype=float), np.asarray(py, dtype=float)
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    if px.shape != py.shape:
        raise ValueError("px and py must have the same shape")
    if X.shape != Y.shape:
        raise ValueError("X and Y must have the same shape")

    inside = np.zeros(px.shape, dtype=bool)
    Xj, Yj = np.roll(X, 1), np.roll(Y, 1)
    # (X[i], Y[i]) -> (Xj[i], Yj[i]) : edge i joins vertex i and the previous vertex (closes the polygon)
    for xi, yi, xj, yj in zip(X, Y, Xj, Yj):
        straddle = (yi > py) != (yj > py)
        # straddle : the edge spans the ray's height. The half-open test (> on both ends) counts a
        #            vertex lying exactly on the ray once, and is never True for a horizontal edge

        x_cross = xi + (py[straddle] - yi) * (xj - xi) / (yj - yi)
        # x_cross : x where the edge meets the horizontal line through the point (yj != yi here)
        inside[straddle] ^= px[straddle] < x_cross
        # ^= : flip inside/outside for every point whose ray crosses this edge (even–odd rule)
    return inside


def _box(X, Y, box) -> tuple:  # (xmin, xmax, ymin, ymax)
    """The sampling box: the one given, or the tight bounding box of the polygon."""
    if box is None:
        return float(np.min(X)), float(np.max(X)), float(np.min(Y)), float(np.max(Y))
    x0, x1, y0, y1 = box
    if not (x1 > x0 and y1 > y0):
        raise ValueError("box must be (xmin, xmax, ymin, ymax) with xmax > xmin, ymax > ymin")
    return box


def hit_or_miss(X, Y, N, rng, box=None):
    """Hit-or-miss area of polygon (X, Y) with N points.

    box : (xmin, xmax, ymin, ymax); default = tight bounding box of the polygon.
    Returns (A_hat, (ci_lo, ci_hi), hit_x, hit_y) — hit points give the MC centroid (E14).

    eq. (12):  A_hat = H / N * A_box,   Var[A_hat] = p (1 - p) / N * A_box^2;
    95 % interval  A_hat ± 1.96 sqrt(p_hat (1 - p_hat) / N) A_box.
    """
    x0, x1, y0, y1 = _box(X, Y, box)
    A_box = (x1 - x0) * (y1 - y0) # area of box
    px = rng.uniform(x0, x1, N) 
    py = rng.uniform(y0, y1, N)
    # px, py : N independent uniform points in the box (numpy.random.default_rng, allowed)

    hit = point_in_polygon(px, py, X, Y)
    p_hat = hit.mean()
    A_hat = p_hat * A_box
    half = 1.96 * np.sqrt(p_hat * (1 - p_hat) / N) * A_box
    return A_hat, (A_hat - half, A_hat + half), px[hit], py[hit]

def hit_or_miss_stratified(X, Y, N, K, rng, box=None):
    """Stratified variant: K cells, N / K points each.

    The box is cut into a k x k grid of equal cells (K = k^2); m = N / K uniform points in every cell.
    A_hat = sum over cells of p_c * A_cell; its variance is sum A_cell^2 p (1 - p) / m over cells, never larger
    than the plain estimator's (cells that are entirely inside or outside contribute nothing).
    Returns (A_hat, (ci_lo, ci_hi), hit_x, hit_y) like hit_or_miss.
    """
    k = int(round(np.sqrt(K))) # k * k = K
    if k * k != K:
        raise ValueError("K must be a perfect square (k x k grid of cells)")
    if N % K != 0:
        raise ValueError("N must be a multiple of K")
    m = N // K
    # m : points per cell
    if m < 2:
        raise ValueError("need at least 2 points per cell to estimate the variance (N >= 2K)")
    
    x0, x1, y0, y1 = _box(X, Y, box)
    wx, wy = (x1 - x0) / k, (y1 - y0) / k # length of a unit cell
    A_cell = wx * wy
    ix, iy = np.divmod(np.arange(K), k)
    px = x0 + (ix[:, None] + rng.random((K, m))) * wx  
    py = y0 + (iy[:, None] + rng.random((K, m))) * wy 
    hit = point_in_polygon(px, py, X, Y)
    p_c = hit.mean(axis=1) 
    A_hat = A_cell * p_c.sum()    
    half = 1.96 * A_cell * np.sqrt(np.sum(p_c * (1 - p_c)) / (m - 1))
    return A_hat, (A_hat - half, A_hat + half), px[hit], py[hit]


def repeat(estimator, M, seed, exact):
    """Run estimator(rng) -> (A_hat, (lo, hi), ...) M times with independent seeded streams.

    Returns (rms_error, coverage of the 95 % interval).
    """
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(M)]
    est, cover = [], []
    for rng in rngs:
        A_hat, (lo, hi), *_ = estimator(rng)
        est.append(A_hat)
        cover.append(lo <= exact <= hi)
    est = np.asarray(est)
    return float(np.sqrt(np.mean((est - exact) ** 2))), float(np.mean(cover))