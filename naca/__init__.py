"""Set E — Geometry from Measured Outlines.

Layers (each module only imports the ones above it):

    quadrature.py   E5  integration rules (callable form and data form)
    spline.py       E5  cubic spline + spline quadrature
    shapes.py       E4  NACA 4-digit sections and the ellipse
    geometry.py     E6  area / centroid / second moments / perimeter
    montecarlo.py   E7  ray casting, hit-or-miss
    reference.py        reference values (exact or from the README sanity checks)
    study.py            convergence-study helpers shared by analysis/ scripts
"""
