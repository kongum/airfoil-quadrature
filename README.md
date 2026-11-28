# Set E — Geometry from Measured Outlines

## Layout

```
naca/            library (Implementation, Part II)
  quadrature.py    E5  trapezoid, simpson, romberg, adaptive_simpson, gauss_nodes, gauss_legendre,
                       *_data forms, Counter, substitute_s2
  spline.py        E5  CubicSpline, spline_quadrature, solve_tridiagonal (own Thomas solver)
  shapes.py        E4  NACA4("0012"), Ellipse — common curve interface point/d_point/period
  geometry.py      E6  graph form, props_closed (Green), props_polygon (shoelace)
  montecarlo.py    E7  point_in_polygon, hit_or_miss, stratified, repeat
  reference.py         reference values (state which one each error is measured against)
  study.py             counted, convergence_study, fit_slope, fit_rate, first_below, plot_loglog, plot_semilogy, savefig
tests/           verification of E5–E7 (verify_quadrature, verify_geometry, verify_montecarlo)
analysis/        one script per figure/table (Analysis, Part III)
figures/         output
legacy/          the original E4–E6 scripts before the restructuring
```

All commands run from the project root with `-m` (e.g. `python3 -m tests.verify_geometry`).
Running a file by its path (`python3 tests/verify_geometry.py`) cannot find the `naca` package.

## API reference

Module dependencies (imports only go downward):

```
quadrature.py ──> geometry.py, study.py ──> tests/, analysis/
shapes.py, spline.py, montecarlo.py, reference.py ──> tests/, analysis/
```

`shapes.py` imports nothing from the package; `geometry.props_closed` receives a `NACA4` or
`Ellipse` object and uses only its curve interface (`point`, `d_point`, `period`, `corners`).

Status: ✅ implemented · ⬜ not yet implemented (raises `NotImplementedError`).
Notation: φ (`phi`) = curve parameter, θ (`theta`) = camber-line angle (as in Readme.pdf).

### `naca/quadrature.py` — quadrature rules (E5)

**`Counter(f)`** ✅ — class
- `f (callable) -> Counter`
- `f`: the function to wrap.
- Callable wrapper: `fc(x)` returns `f(x)` and adds the number of points in `x` to `fc.n`. `reset()` sets `n` back to 0.

**`function_to_table(f, a, b, n)`** ✅
- `f (callable), a (float), b (float), n (int) -> tuple (ndarray, ndarray)`
- `f`: integrand · `a, b`: interval · `n`: number of subintervals.
- Samples `f` at `n + 1` equally spaced nodes; links the callable rules to the data rules.

**`substitute_s2(g)`** ✅
- `g (callable) -> callable`
- `g`: integrand in `x`.
- Returns `s ↦ g(s²)·2s` (substitution x = s²). Integrate it over `[√a, √b]`.

**`trapezoid_data(xi, fi)`** ✅
- `xi (array-like), fi (array-like) -> float`
- `xi`: nodes (any spacing, any order) · `fi`: values at the nodes.
- Composite trapezoid rule on data.

**`simpson_data(xi, fi)`** ✅
- `xi (array-like, odd length), fi (array-like) -> float`
- `xi`: nodes (may be non-uniform) · `fi`: values.
- Composite Simpson on data; each 3-point panel is exact for quadratics, also for unequal spacing.

**`trapezoid(f, a, b, n)`** ✅
- `f (callable), a (float), b (float), n (int) -> float`
- `n`: number of subintervals (`n + 1` evaluations).
- Composite trapezoid. Over one full period it is the periodic trapezoid rule.

**`simpson(f, a, b, n)`** ✅
- `f (callable), a (float), b (float), n (int, even) -> float`
- `n`: number of subintervals (`n + 1` evaluations).
- Composite Simpson.

**`romberg(f, a, b, levels, tol=None, return_table=False)`** ✅
- `f (callable), a (float), b (float), levels (int), tol (float or None), return_table (bool) -> float, or tuple (float, ndarray)`
- `levels`: rows of the tableau (`2**(levels-1) + 1` evaluations) · `tol`: stop early when the diagonal changes less than `tol` (`None` = run all levels) · `return_table`: also return the tableau `R`.
- Richardson extrapolation of trapezoid values; the tableau shows where extrapolation fails (E8).

**`adaptive_simpson(f, a, b, tol, max_depth=50, record=None)`** ✅
- `f (callable), a (float), b (float), tol (float), max_depth (int), record (list or None) -> float`
- `tol`: target accuracy · `max_depth`: recursion limit · `record`: list that receives every evaluated node.
- Recursively halves intervals where the Simpson error estimate is too large; `record` gives the node distribution for E9.

**`gauss_nodes(n)`** ✅
- `n (int) -> tuple (ndarray, ndarray)`
- `n`: number of points.
- Gauss–Legendre nodes (ascending) and weights on [−1, 1]; nodes are the roots of P_n found by our own Newton iteration.

**`gauss_legendre(f, a, b, n)`** ✅
- `f (callable), a (float), b (float), n (int) -> float`
- `n`: number of points (`n` evaluations).
- n-point Gauss–Legendre rule mapped from [−1, 1] to [a, b]; exact for polynomials of degree ≤ 2n − 1.

Internal helpers: `_eval(f, x)` evaluates `f` on an array in one call (fills constants, rejects wrong shapes);
`_check_table(xi, fi)` validates and sorts data; `_legendre(n, x)` returns P_n(x) and P_n′(x) by the three-term recurrence.

### `naca/spline.py` — cubic spline (E5)

**`CubicSpline(x, y, bc="natural")`** ✅ — class
- `x (array-like), y (array-like), bc (str or tuple) -> CubicSpline`
- `x, y`: data · `bc`: `"natural"`, `"not-a-knot"` or `("clamped", dy0, dyn)`.
- Interpolating cubic spline. Methods: `__call__(t)` value, `derivative(t)` first derivative, `integrate()` exact integral over [x₀, xₙ].

**`spline_quadrature(xi, fi, bc="natural")`** ✅
- `xi (array-like), fi (array-like), bc (str or tuple) -> float`
- Integrates the interpolating spline exactly (data-form rule).

### `naca/shapes.py` — outline generators (E4)

**`sign(phi)`** ✅
- `phi (float or ndarray) -> ndarray (float, -1.0 or +1.0)`
- −1 on [0, π) (lower surface), +1 on [π, 2π) (upper surface).

**`NACA4(code)`** ✅ — class
- `code (str, 4 digits) -> NACA4`
- `code`: e.g. `"0012"`, `"2412"`; sets `m` (max camber), `p` (its position), `t` (max thickness), `period = (0, 2π)`, `corners`.
- NACA four-digit section with chord 1.

| Member | Input -> output | Role |
|---|---|---|
| `symmetric` (property) | none -> bool | `m == 0` |
| `yt(x)` | x (float or ndarray, 0..1) -> ndarray | thickness distribution, eq. (1) |
| `dyt_ds(s)` | s (float or ndarray, 0..1) -> ndarray | d/ds y_t(s²), smooth at the nose |
| `yc(x)` | x (float or ndarray) -> ndarray | camber line, eq. (2) |
| `upper(x)`, `lower(x)` | x (float or ndarray) -> tuple (ndarray, ndarray) | surface points (x, y), eq. (3) |
| `point(phi)` | phi (float or ndarray, 0..2π) -> tuple (ndarray, ndarray) | closed CCW outline, x = sin²(φ/2) |
| `d_point(phi)` | phi (float or ndarray, 0..2π) -> tuple (ndarray, ndarray) | (dx/dφ, dy/dφ), analytic |
| `polygon(n, spacing="cosine")` | n (int), spacing (str) -> tuple (ndarray, ndarray) | CCW polygon, `n` points per surface, `2n − 2` vertices; `spacing` = `"uniform"` or `"cosine"` |

Internal: `_camber(x)` returns (y_c, y_c′, y_c″); `_surface(x, sigma)` applies eq. (3) with `sigma = +1` (upper) or `−1` (lower).

**`Ellipse(a=1.0, b=0.5)`** ✅ — class
- `a (float), b (float) -> Ellipse`
- `a, b`: semi-axes in x and y.
- Control shape with known exact answers; no corners.

| Member | Input -> output | Role |
|---|---|---|
| `point(phi)` | phi (float or ndarray, 0..2π) -> tuple (ndarray, ndarray) | (a cos φ, b sin φ) |
| `d_point(phi)` | phi (float or ndarray, 0..2π) -> tuple (ndarray, ndarray) | (−a sin φ, b cos φ) |
| `upper(x)`, `lower(x)` | x (float or ndarray) -> tuple (ndarray, ndarray) | graph form on [−a, a] |
| `polygon(n)` | n (int) -> tuple (ndarray, ndarray) | CCW polygon with `n` vertices |

### `naca/geometry.py` — geometric properties (E6)

**`integrate(g, a, b, rule="simpson", n=64, tol=1e-10, subst=False)`** ✅
- `g (callable), a (float), b (float), rule (str or callable), n (int), tol (float), subst (bool) -> float`
- `rule`: `"trapezoid"`, `"simpson"`, `"romberg"`, `"adaptive"`, `"gauss"` or a callable `rule(f, a, b, n)` · `n`: subintervals / levels / points depending on the rule · `tol`: for Romberg and adaptive · `subst`: apply x = s² first.
- Common entry point for every integral in this module.

**`area_graph(yu, yl, a, b, **kw)`** ✅
- `yu (callable), yl (callable), a (float), b (float), **kw (dict) -> float`
- `yu, yl`: upper / lower surface heights as functions of x · `**kw`: keyword options (dict) passed to `integrate`, e.g. `rule`, `n`, `subst`.
- Area, eq. (4).

**`centroid_graph(yu, yl, a, b, **kw)`** ✅
- `yu (callable), yl (callable), a (float), b (float), **kw (dict) -> tuple (float, float)`
- Centroid (x̄, ȳ), eq. (4).

**`second_moments_graph(yu, yl, a, b, **kw)`** ✅
- `yu (callable), yl (callable), a (float), b (float), **kw (dict) -> tuple (float, float)`
- (I_x about the x-axis, I_y about the y-axis), eq. (5).

**`perimeter_graph_s(dyu_ds, dyl_ds, a, b, **kw)`** ✅
- `dyu_ds (callable), dyl_ds (callable), a (float), b (float), **kw (dict) -> float`
- `dyu_ds, dyl_ds`: d/ds [y(s²)] of each surface (e.g. `NACA4.dyt_ds`) · `subst=True` is rejected (already in s).
- Perimeter, eq. (6), written in s = √x so the integrand is finite at the nose.

**`props_closed(curve, N, rule="trapezoid", breaks=None, tol=1e-10)`** ✅
- `curve (NACA4 or Ellipse), N (int), rule (str or callable), breaks (sequence or None), tol (float) -> dict`
- `curve`: object with `point`, `d_point`, `period` · `N`: subintervals per period (per piece with `breaks`) · `breaks`: φ values to split at, e.g. `curve.corners`.
- Green's theorem, eq. (8): returns `dict(A, L, xbar, ybar, Ix, Iy, Iyc)`. Default trapezoid over a full period = periodic trapezoid rule.

**`props_polygon(X, Y)`** ✅
- `X (ndarray), Y (ndarray) -> dict`
- `X, Y`: CCW polygon vertices (last vertex not repeated), e.g. from `polygon()`.
- Shoelace formula, eq. (9): same dict as `props_closed`.

**`perimeter_spline(X, Y, bc="not-a-knot", n_gauss=5)`** ✅
- `X, Y (array-like), bc (str or tuple), n_gauss (int) -> float`
- `X, Y`: points of an OPEN curve (e.g. one surface, nose → tail) · `bc`: spline end condition · `n_gauss`: Gauss points per spline piece.
- Arc length of the parametric cubic spline (X(t), Y(t)), t = cumulative chord length; uses `CubicSpline.derivative`. For a closed outline, call once per surface and add (E11, E12).

### `naca/montecarlo.py` — Monte Carlo (E7)

**`point_in_polygon(px, py, X, Y)`** ✅
- `px, py (ndarray), X, Y (ndarray) -> ndarray (bool)`
- `px, py`: query points · `X, Y`: polygon.
- Even–odd ray-casting test.

**`hit_or_miss(X, Y, N, rng, box=None)`** ✅
- `X, Y (ndarray), N (int), rng (numpy Generator), box (tuple or None) -> tuple (float, tuple, ndarray, ndarray)`
- `N`: number of random points · `rng`: seeded generator · `box`: (xmin, xmax, ymin, ymax), default = tight bounding box.
- Hit-or-miss area, 95 % confidence interval, and the hit points (for the MC centroid).

**`hit_or_miss_stratified(X, Y, N, K, rng, box=None)`** ✅
- `X, Y (ndarray), N (int), K (int), rng (numpy Generator), box (tuple or None) -> tuple`
- `K`: number of cells.
- Stratified variant: k × k grid of equal cells (`K = k²`), `N / K` points per cell; needs `N` a multiple of `K` and `N ≥ 2K`.

**`repeat(estimator, M, seed, exact)`** ✅
- `estimator (callable: rng -> tuple), M (int), seed (int), exact (float) -> tuple (float, float)`
- `estimator`: one Monte Carlo run · `M`: repetitions · `seed`: master seed · `exact`: reference area.
- Runs `M` independent seeded repetitions; returns (RMS error, coverage of the 95 % interval).

### `naca/reference.py` — reference values

| Name | Contents |
|---|---|
| `NACA0012` | `A` (exact, 0.081706), `L`, `xbar`, `ybar`, `Ix`, `Iy`, `Iyc` — Readme.pdf sanity values |
| `NACA2412` | `A`, `L`, `xbar`, `ybar` — Readme.pdf sanity values |
| `ELLIPSE` | `A`, `L`, `xbar`, `ybar`, `Ix`, `Iy` for a = 1, b = 0.5 (exact) |

### `naca/study.py` — convergence-study helpers

**`counted(rule, f, *args, **kw)`**
- `rule (callable), f (callable), *args (tuple), **kw (dict) -> tuple (float, int)`
- `rule`: a quadrature rule · `f`: integrand · `*args`: remaining positional arguments (tuple), e.g. `(a, b, n)` · `**kw`: keyword arguments (dict), e.g. `{"tol": None}`; both passed to `rule`.
- Runs `rule` once on a fresh `Counter(f)`; returns (value, number of evaluations).

**`convergence_study(method, ns, exact)`**
- `method (callable: n -> (float, int)), ns (iterable), exact (float) -> tuple (ndarray, ndarray, ndarray)`
- `method`: usually a lambda around `counted` · `ns`: values of n to try · `exact`: reference value.
- Returns (evaluation counts, absolute errors, values).

**`fit_slope(N, err, tail=None, floor=1e-14)`**
- `N (array-like), err (array-like), tail (int or None), floor (float) -> float`
- `tail`: use only the last k points · `floor`: drop errors at rounding level.
- Algebraic order: least-squares slope p of log(err) vs log(N), err ≈ C·N^p; `nan` if fewer than 2 points remain.

**`fit_rate(N, err, tail=None, floor=1e-14)`**
- same arguments `-> float`
- Exponential rate: α in err ≈ C·e^(−αN), i.e. minus the slope of log(err) vs N (E10, Gauss).

**`first_below(N, err, level=1e-13)`**
- `N, err (array-like), level (float) -> int or None`
- Smallest N whose error is below `level`; for rules too fast for a meaningful slope.

**`plot_loglog(ax, N, err, label, slope=None, fmt="o-", **plot_kw)`**
- `ax (matplotlib Axes), N, err (array-like), label (str), slope (float or None), fmt (str), **plot_kw (dict) -> list`
- err vs N on log–log axes; the measured slope goes into the legend; zero errors are skipped.

**`plot_semilogy(ax, N, err, label, rate=None, fmt="o-", **plot_kw)`**
- as `plot_loglog`, but only the y-axis is logarithmic (exponential convergence is a straight line); `rate` goes into the legend.

**`reference_slope(ax, N, err0, p, label=None, **plot_kw)`**
- `ax (matplotlib Axes), N (array-like), err0 (float), p (float), label (str or None), **plot_kw (dict) -> list`
- Dashed guide line err = err0·(N/N[0])^p for the theoretical order p.

**`style_axes(ax, xlabel, ylabel, title=None, legend=True)`**
- Axis labels (with units), light grid on major and minor ticks, legend.

**`savefig(fig, name)`**
- `fig (Figure), name (str) -> Path`
- `tight_layout`, then save to `<project>/figures/<name>` (created if missing), wherever the script is run from. `FIGURES` is that folder (tables are written there too).

## Verification

| Script | Checks |
|---|---|
| `python -m tests.verify_quadrature` | E5: every rule on ∫₀¹ eˣ dx; Gauss nodes vs a published table (Abramowitz & Stegun 25.4); Gauss exactness up to degree 2n − 1 |
| `python -m tests.verify_geometry`   | E6: graph vs closed form on NACA 0012 and the ellipse for every rule; direct comparison of (a) graph form and (b) closed form on NACA 0012; polygon formulas exact on a rectangle, convergent on the ellipse and NACA 0012 |
| `python -m tests.verify_montecarlo` | E7: ray casting on a square and non-convex polygons (L-shape exact rule; star and NACA 2412 vs `matplotlib.path`, check only); hit-or-miss RMS vs eq. (12), coverage, N^-1/2, seeds; stratified variant |

## Figures and tables

| Task | Script | Output |
|---|---|---|
| E8  | `python -m analysis.E08` | `figures/Figure_E08.pdf` |
| E9  | `python -m analysis.E09` | `figures/Figure_E09.pdf` |
| E10 | `python -m analysis.E10` | `figures/Figure_E10.pdf` |
| E11 | `python -m analysis.E11` | `figures/Figure_E11.pdf` |
| E12 | `python -m analysis.E12` | `figures/Figure_E12.pdf`, `figures/Table_E12.tex` |
| E13 | `python -m analysis.E13` | `figures/Figure_E13.pdf` |
| E14 | `python -m analysis.E14` | `figures/Table_E14.tex` |

Random seeds are fixed in each script. Machine used for timings: (fill in).
