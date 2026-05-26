"""
In this script intial conditions can be added. 
"""

import numpy as np

from .prim2con import prim_to_cons
from .boundary_conditions import fill_boundary

def initialize_sedov(nx, ny, ng, xmin, xmax, ymin, ymax, gamma):
    """Sedov blast wave initial condition."""
    nx_tot = nx + 2*ng
    ny_tot = ny + 2*ng

    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny

    x = xmin + (np.arange(nx_tot) - ng + 0.5) * dx
    y = ymin + (np.arange(ny_tot) - ng + 0.5) * dy
    X, Y = np.meshgrid(x, y, indexing="ij")

    q = np.zeros((nx_tot, ny_tot, 4))
    q[..., 0] = 1.0
    q[..., 1] = 0.0
    q[..., 2] = 0.0
    q[..., 3] = 0.0#1.0e-5

    E_blast = 1.0
    r_blast = 0.02
    r = np.sqrt(X*X + Y*Y)
    mask = r < r_blast

    area = np.sum(mask) * dx * dy
    e_added = E_blast / area
    q[mask, 3] += (gamma - 1.0) * e_added

    U = prim_to_cons(q, gamma)
    fill_boundary(U, ng)
    return U, x, y, dx, dy


def initialize_kelvin_helmholtz(nx, ny, ng, xmin, xmax, ymin, ymax, gamma):
    """Double shear layer Kelvin-Helmholtz initial condition."""
    nx_tot = nx + 2*ng
    ny_tot = ny + 2*ng

    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny

    x = xmin + (np.arange(nx_tot) - ng + 0.5) * dx
    y = ymin + (np.arange(ny_tot) - ng + 0.5) * dy
    X, Y = np.meshgrid(x, y, indexing="ij")

    rho_heavy = 2.0
    rho_light = 1.0
    u0 = 0.5
    p0 = 2.5

    delta = 0.005
    perturb_amp = 0.08
    perturb_width = 0.05
    mode = 3.0

    strip = 0.5 * (
        np.tanh((Y + 0.25) / delta)
        - np.tanh((Y - 0.25) / delta)
    )

    q = np.zeros((nx_tot, ny_tot, 4))
    q[..., 0] = rho_light + (rho_heavy - rho_light) * strip
    q[..., 1] = -u0 + 2.0 * u0 * strip
    q[..., 2] = perturb_amp * np.sin(2.0*np.pi*mode*X) * (
        np.exp(-((Y - 0.25)**2) / perturb_width**2)
        + np.exp(-((Y + 0.25)**2) / perturb_width**2)
    )
    q[..., 3] = p0

    U = prim_to_cons(q, gamma)
    fill_boundary(U, ng)
    return U, x, y, dx, dy