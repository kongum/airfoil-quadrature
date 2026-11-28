import numpy as np

NACA0012 = dict(A=0.081706, L=2.039549, xbar=0.41789, ybar=0.0,
                Ix=6.7770e-5, Iy=1.87103e-2, Iyc=4.4419e-3)

NACA2412 = dict(A=0.081777, L=2.041679, xbar=0.41776, ybar=0.01563)

_a, _b = 1.0, 0.5
ELLIPSE = dict(A=np.pi * _a * _b,
               L=4.8442241103,            # 4 a E(e), e = sqrt(3)/2
               xbar=0.0, ybar=0.0,
               Ix=np.pi * _a * _b ** 3 / 4,
               Iy=np.pi * _a ** 3 * _b / 4)
