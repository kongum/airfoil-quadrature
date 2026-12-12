# airfoil-quadrature

Computes the **area, perimeter, centroid and second moments** of NACA 4-digit airfoils (and an ellipse)
with several numerical integration methods, and compares how the error of each method falls with the
number of function evaluations.
The assignment is described in `Readme.pdf`.

## Layout

```
naca/        library (integration rules, shapes, geometric properties, Monte Carlo, convergence-study tools)
tests/       verification scripts for the naca modules (verify_*.py)
analysis/    experiment scripts E08–E14
figures/     figures (PDF) and tables (TeX) produced by the experiments
output/      text output of every script, saved by run_all.py
run_all.py   runs every script in tests/ and analysis/
```

### `naca/` modules

| Module | Stage | Contents |
|---|---|---|
| `quadrature.py` | E5 | Integration rules: trapezoid, Simpson, Romberg, adaptive Simpson, Gauss–Legendre (callable form and data form) |
| `spline.py` | E5 | Cubic spline (own Thomas-algorithm solver) and spline quadrature |
| `shapes.py` | E4 | NACA 4-digit sections and the ellipse, with a common curve interface `point`, `d_point`, `period`, `corners` |
| `geometry.py` | E6 | Area, centroid, second moments, perimeter, in graph form, closed-curve form and point-data form |
| `montecarlo.py` | E7 | Point-in-polygon test (ray casting), hit-or-miss area estimates |
| `reference.py` | | Reference values (exact, or the sanity-check values from `Readme.pdf`) |
| `study.py` | | Convergence-study tools: `Counter`, `counted`, `convergence_study`, slope and rate fits, plotting helpers |

Each module imports only modules listed above it in this table.
- The integration routines in `geometry` take the rule by name: `rule="trapezoid" | "simpson" | "romberg" | "adaptive" | "gauss"`.
- `study` does not import matplotlib; its plotting helpers only use the `Axes` passed to them.

## Experiments (`analysis/`)

| Experiment | Contents | Output |
|---|---|---|
| E08 | NACA 0012 area: convergence of each rule, variable x vs the substitution x = s², why Romberg extrapolation fails | `Figure_E08.pdf` |
| E09 | NACA 0012 perimeter: convergence of the substituted integral, adaptive-Simpson node distribution on the unsubstituted integral | `Figure_E09.pdf` |
| E10 | Closed-curve form: exponential convergence for the ellipse, algebraic for the airfoil because of its corners; Gauss split at the corners converges exponentially | `Figure_E10.pdf` |
| E11 | Area and perimeter from point data (uniform and cosine spacing): shoelace formula, Simpson, splines | `Figure_E11.pdf` |
| E12 | Point data with measurement noise: bias and standard deviation of area and perimeter | `Table_E12.tex` |
| E13 | Monte Carlo area (NACA 2412): RMS error, confidence-interval coverage, comparison with deterministic methods | `Figure_E13.pdf` |
| E14 | Summary table of the properties of NACA 0012 and 2412: split Gauss, polygon and Monte Carlo, with the trusted digits of each value | `Table_E14.tex` |

`figures/Figure_E04.pdf` is the shape plot produced by `tests/verify_shapes.py`.

## Running

Requirements: Python 3.10 or later, numpy, matplotlib (checked with Python 3.13.2, numpy 2.2.5, matplotlib 3.10.1).

Run from the project root:

```bash
# everything: regenerates output/<folder>/<name>.txt and figures/
python3 run_all.py

# a single script
python3 -m tests.verify_quadrature
python3 -m analysis.E10
```

- `run_all.py` deletes and recreates `output/` when it starts.
- A full run takes about 4–5 minutes. Most of it is E11 with uniform spacing (n up to about 10 million), which uses about 3.6 GB of memory.
- On every run, only the creation time (`CreationDate`) inside the figure PDFs changes.

## Verification (`tests/`)

| Script | Checks |
|---|---|
| `verify_shapes.py` | NACA eqs. (1)–(3), uniform / cosine point spacing, the ellipse |
| `verify_quadrature.py` | Every rule on ∫₀¹ eˣ dx, Gauss–Legendre nodes and weights against a published table (Abramowitz & Stegun), exactness for polynomials of degree 2n − 1 |
| `verify_geometry.py` | Graph form vs closed-curve form on NACA 0012 and the ellipse |
| `verify_montecarlo.py` | Point-in-polygon (square, L-shaped polygon), hit-or-miss RMS and 95 % confidence-interval coverage, stratified sampling |

Type check: `python3 -m mypy naca/`
