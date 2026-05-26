"""
This script contains funcions for time integration. The RK4 method is used in
combination with an adaptive timestep based on the max speed.
"""

import numpy as np

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    njit = None

from .rhs import compute_rhs, compute_rhs_numba, _reconstruction_id, _flux_solver_id
from .boundary_conditions import fill_boundary, fill_boundary_numba
from .con2prim import cons_to_prim


def rk4_step(U, dt, dx, dy, gamma, ng, reconstruction_method, flux_solver):
    """fourth order Runge Kutta step."""
    if NUMBA_AVAILABLE:
        recon_id = _reconstruction_id(reconstruction_method)
        solver_id = _flux_solver_id(flux_solver)
        return rk4_step_numba(U, dt, dx, dy, gamma, ng, recon_id, solver_id)

    k1 = compute_rhs(U.copy(), dx, dy, gamma, ng, reconstruction_method, flux_solver)
    k2 = compute_rhs(U + 0.5*dt*k1, dx, dy, gamma, ng, reconstruction_method, flux_solver)
    k3 = compute_rhs(U + 0.5*dt*k2, dx, dy, gamma, ng, reconstruction_method, flux_solver)
    k4 = compute_rhs(U + dt*k3, dx, dy, gamma, ng, reconstruction_method, flux_solver)

    U_new = U + dt/6.0 * (k1 + 2.0*k2 + 2.0*k3 + k4)
    fill_boundary(U_new, ng)
    return U_new


def timestep(U, dx, dy, gamma, cfl, ng):
    """CFL timestep using max signal speed in each direction."""
    if NUMBA_AVAILABLE:
        return timestep_numba(U, dx, dy, gamma, cfl, ng)

    q = cons_to_prim(U, gamma)

    rho = q[ng:-ng, ng:-ng, 0]
    u = q[ng:-ng, ng:-ng, 1]
    v = q[ng:-ng, ng:-ng, 2]
    p = q[ng:-ng, ng:-ng, 3]

    c = np.sqrt(gamma * p / rho)
    max_speed_x = np.max(np.abs(u) + c)
    max_speed_y = np.max(np.abs(v) + c)

    return cfl * min(dx / max_speed_x, dy / max_speed_y)


if NUMBA_AVAILABLE:
    @njit(cache=True)
    def rk4_step_numba(U, dt, dx, dy, gamma, ng, reconstruction_id, flux_solver_id):
        k1 = compute_rhs_numba(U, dx, dy, gamma, ng, reconstruction_id, flux_solver_id)
        k2 = compute_rhs_numba(U + 0.5*dt*k1, dx, dy, gamma, ng, reconstruction_id, flux_solver_id)
        k3 = compute_rhs_numba(U + 0.5*dt*k2, dx, dy, gamma, ng, reconstruction_id, flux_solver_id)
        k4 = compute_rhs_numba(U + dt*k3, dx, dy, gamma, ng, reconstruction_id, flux_solver_id)

        U_new = U + dt/6.0 * (k1 + 2.0*k2 + 2.0*k3 + k4)
        fill_boundary_numba(U_new, ng)
        return U_new

    @njit(cache=True)
    def timestep_numba(U, dx, dy, gamma, cfl, ng):
        nx_tot, ny_tot, _ = U.shape
        max_speed_x = 0.0
        max_speed_y = 0.0

        for i in range(ng, nx_tot - ng):
            for j in range(ng, ny_tot - ng):
                rho = U[i, j, 0]
                u = U[i, j, 1] / rho
                v = U[i, j, 2] / rho
                E = U[i, j, 3]
                p = (gamma - 1.0) * (E - 0.5*rho*(u*u + v*v))
                c = np.sqrt(gamma * p / rho)

                speed_x = abs(u) + c
                speed_y = abs(v) + c

                if speed_x > max_speed_x:
                    max_speed_x = speed_x
                if speed_y > max_speed_y:
                    max_speed_y = speed_y

        dt_x = dx / max_speed_x
        dt_y = dy / max_speed_y
        if dt_x < dt_y:
            return cfl * dt_x
        return cfl * dt_y
else:
    rk4_step_numba = None
    timestep_numba = None
