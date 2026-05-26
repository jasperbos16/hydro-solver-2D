"""
Script for converting primitive variables to conserved. One function converts the
whole domain and one only converts a single statevector (to be used in the Riemann solver)
"""

import numpy as np

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:  
    NUMBA_AVAILABLE = False
    njit = None


def prim_to_cons(q, gamma):
    """Convert primitive variables q=[rho,u,v,p] to conserved variables."""
    U = np.zeros_like(q)

    rho = q[..., 0]
    u = q[..., 1]
    v = q[..., 2]
    p = q[..., 3]

    U[..., 0] = rho
    U[..., 1] = rho * u
    U[..., 2] = rho * v
    U[..., 3] = p / (gamma - 1.0) + 0.5 * rho * (u*u + v*v)

    return U


def prim_to_cons_1d(q, gamma):
    """Convert one primitive state [rho,u,v,p] to [rho,rho*u,rho*v,E]."""
    rho, u, v, p = q
    E = p / (gamma - 1.0) + 0.5 * rho * (u*u + v*v)
    return np.array([rho, rho*u, rho*v, E])


if NUMBA_AVAILABLE:
    @njit(cache=True)
    def prim_to_cons_1d_numba(rho, u, v, p, gamma, Uout):
        """Fill Uout with conserved variables for one primitive state."""
        E = p / (gamma - 1.0) + 0.5 * rho * (u*u + v*v)
        Uout[0] = rho
        Uout[1] = rho*u
        Uout[2] = rho*v
        Uout[3] = E
else:
    prim_to_cons_1d_numba = None
