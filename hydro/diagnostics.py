"""
This script enables diagnostics (min and max of primitive statevector) 
and contains a function to compute vorticity (should you want to)
"""

import numpy as np
from .con2prim import cons_to_prim


def print_primitive_minmax(U, gamma, ng, step, t):
    """Print min/max primitive variables in whole region."""
    q = cons_to_prim(U, gamma)

    rho = q[ng:-ng, ng:-ng, 0]
    u = q[ng:-ng, ng:-ng, 1]
    v = q[ng:-ng, ng:-ng, 2]
    p = q[ng:-ng, ng:-ng, 3]

    print(
        f"step = {step:5d}, t = {t:.6e} | "
        f"rho[min,max]=[{rho.min():.6e}, {rho.max():.6e}] | "
        f"u[min,max]=[{u.min():.6e}, {u.max():.6e}] | "
        f"v[min,max]=[{v.min():.6e}, {v.max():.6e}] | "
        f"p[min,max]=[{p.min():.6e}, {p.max():.6e}]"
    )


def compute_vorticity(u, v, dx, dy):
    """Compute omega_z = dv/dx - du/dy."""
    dv_dx = np.gradient(v, dx, axis=0, edge_order=2)
    du_dy = np.gradient(u, dy, axis=1, edge_order=2)
    return dv_dx - du_dy