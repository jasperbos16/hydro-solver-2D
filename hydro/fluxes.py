"""
In this script the final fluxes are computed from the primitive state at the 
interface
"""

import numpy as np

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:  
    NUMBA_AVAILABLE = False
    njit = None


def euler_flux_from_prim(q, gamma, direction):
    """Flux from primitive state q=[rho,u,v,p]."""
    rho, u, v, p = q
    E = p / (gamma - 1.0) + 0.5 * rho * (u*u + v*v)

    if direction == "x":
        return np.array([rho*u, rho*u*u + p, rho*u*v, (E + p)*u])

    if direction == "y":
        return np.array([rho*v, rho*u*v, rho*v*v + p, (E + p)*v])

    raise ValueError("direction must be 'x' or 'y'")


if NUMBA_AVAILABLE:
    @njit(cache=True)
    def euler_flux_from_prim_numba(rho, u, v, p, gamma, direction_id, Fout):
        """Fill F_out with flux. direction_id: 0=x, 1=y."""
        E = p / (gamma - 1.0) + 0.5 * rho * (u*u + v*v)

        if direction_id == 0:
            Fout[0] = rho*u
            Fout[1] = rho*u*u + p
            Fout[2] = rho*u*v
            Fout[3] = (E + p)*u
        else:
            Fout[0] = rho*v
            Fout[1] = rho*u*v
            Fout[2] = rho*v*v + p
            Fout[3] = (E + p)*v
else:
    euler_flux_from_prim_numba = None
