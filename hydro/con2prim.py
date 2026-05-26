"""
Script for primitive variable recovery. This script also sets nonphysical values 
to atmosphere
"""

import numpy as np

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    njit = None


def cons_to_prim(U, gamma):
    """Convert conserved variables U=[rho,rho*u,rho*v,E] to primitives."""
    q = np.zeros_like(U)

    rho = U[..., 0]
    u = U[..., 1] / rho
    v = U[..., 2] / rho
    E = U[..., 3]

    p = (gamma - 1.0) * (E - 0.5 * rho * (u*u + v*v))

    q[..., 0] = rho
    q[..., 1] = u
    q[..., 2] = v
    q[..., 3] = p

    return q


def enforce_primitive_floor(q, small_rho=1.0e-12, small_p=1.0e-12):
    """Keep reconstructed primitive states physical."""
    q_safe = q.copy()
    q_safe[..., 0] = np.maximum(q_safe[..., 0], small_rho)
    q_safe[..., 3] = np.maximum(q_safe[..., 3], small_p)
    return q_safe


if NUMBA_AVAILABLE:
    @njit(cache=True)
    def cons_to_prim_numba(U, q, gamma):
        """Fill q with primitive variables from U."""
        nx_tot, ny_tot, _ = U.shape
        for i in range(nx_tot):
            for j in range(ny_tot):
                rho = U[i, j, 0]
                u = U[i, j, 1] / rho
                v = U[i, j, 2] / rho
                E = U[i, j, 3]
                p = (gamma - 1.0) * (E - 0.5 * rho * (u*u + v*v))

                q[i, j, 0] = rho
                q[i, j, 1] = u
                q[i, j, 2] = v
                q[i, j, 3] = p

    @njit(cache=True)
    def primitive_floor_scalar(rho, p):
        """Return floored rho,p pair."""
        if rho < 1.0e-12:
            rho = 1.0e-12
        if p < 1.0e-12:
            p = 1.0e-12
        return rho, p
else:
    cons_to_prim_numba = None
    primitive_floor_scalar = None
