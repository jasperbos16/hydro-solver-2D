"""
In this script the RHS of the equation dU/dt = - (dF/dx + dG/dy) is evaluated using the Riemann
solver and reconstruction method. This RHS is later used for time integration.
"""

import numpy as np

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    njit = None

from .boundary_conditions import fill_boundary, fill_boundary_numba
from .con2prim import cons_to_prim, enforce_primitive_floor, cons_to_prim_numba
from .reconstruction_methods import (
    compute_limited_slopes,
    weno5_face_states_x,
    weno5_face_states_y,
    minmod_scalar,
    weno5_left_scalar,
)
from .riemann_solvers import compute_face_flux, compute_face_flux_numba


def _reconstruction_id(reconstruction_method):
    if reconstruction_method == "minmod":
        return 0
    if reconstruction_method == "weno5":
        return 1
    raise ValueError("reconstruction_method must be 'minmod' or 'weno5'")


def _flux_solver_id(flux_solver):
    if flux_solver == "hll":
        return 0
    if flux_solver == "hllc":
        return 1
    raise ValueError("flux_solver must be 'hll' or 'hllc'")


def compute_rhs(U, dx, dy, gamma, ng, reconstruction_method, flux_solver):
    """compute -(dF/dx + dG/dy) 

    Uses the Numba implementation when Numba is installed. Falls back to the
    pure-Python implementation otherwise.
    """
    if NUMBA_AVAILABLE:
        recon_id = _reconstruction_id(reconstruction_method)
        solver_id = _flux_solver_id(flux_solver)
        return compute_rhs_numba(U, dx, dy, gamma, ng, recon_id, solver_id)

    return compute_rhs_python(U, dx, dy, gamma, ng, reconstruction_method, flux_solver)


def compute_rhs_python(U, dx, dy, gamma, ng, reconstruction_method, flux_solver):
    """Python fallback for -(dF/dx + dG/dy) """
    fill_boundary(U, ng)
    q = cons_to_prim(U, gamma)

    nx_tot, ny_tot, nvar = U.shape
    rhs = np.zeros_like(U)
    Fx = np.zeros((nx_tot + 1, ny_tot, nvar))
    Gy = np.zeros((nx_tot, ny_tot + 1, nvar))

    if reconstruction_method == "minmod":
        dq_x, dq_y = compute_limited_slopes(q)

        for i in range(ng - 1, nx_tot - ng):
            for j in range(ng, ny_tot - ng):
                q_L = enforce_primitive_floor(q[i, j, :] + 0.5*dq_x[i, j, :])
                q_R = enforce_primitive_floor(q[i + 1, j, :] - 0.5*dq_x[i + 1, j, :])
                Fx[i + 1, j, :] = compute_face_flux(q_L, q_R, gamma, "x", flux_solver)

        for i in range(ng, nx_tot - ng):
            for j in range(ng - 1, ny_tot - ng):
                q_L = enforce_primitive_floor(q[i, j, :] + 0.5*dq_y[i, j, :])
                q_R = enforce_primitive_floor(q[i, j + 1, :] - 0.5*dq_y[i, j + 1, :])
                Gy[i, j + 1, :] = compute_face_flux(q_L, q_R, gamma, "y", flux_solver)

    elif reconstruction_method == "weno5":
        qL_x, qR_x = weno5_face_states_x(q, ng)
        qL_y, qR_y = weno5_face_states_y(q, ng)

        for i in range(ng - 1, nx_tot - ng):
            for j in range(ng, ny_tot - ng):
                q_L = enforce_primitive_floor(qL_x[i + 1, j, :])
                q_R = enforce_primitive_floor(qR_x[i + 1, j, :])
                Fx[i + 1, j, :] = compute_face_flux(q_L, q_R, gamma, "x", flux_solver)

        for i in range(ng, nx_tot - ng):
            for j in range(ng - 1, ny_tot - ng):
                q_L = enforce_primitive_floor(qL_y[i, j + 1, :])
                q_R = enforce_primitive_floor(qR_y[i, j + 1, :])
                Gy[i, j + 1, :] = compute_face_flux(q_L, q_R, gamma, "y", flux_solver)

    else:
        raise ValueError("reconstruction_method must be 'minmod' or 'weno5'")

    for i in range(ng, nx_tot - ng):
        for j in range(ng, ny_tot - ng):
            rhs[i, j, :] = -(
                (Fx[i + 1, j, :] - Fx[i, j, :]) / dx
                + (Gy[i, j + 1, :] - Gy[i, j, :]) / dy
            )

    return rhs


if NUMBA_AVAILABLE:
    @njit(cache=True)
    def compute_rhs_numba(U, dx, dy, gamma, ng, reconstruction_id, flux_solver_id):
        """Numba implementation of -(dF/dx + dG/dy) 

        reconstruction_id: 0=minmod, 1=weno5
        flux_solver_id:    0=hll,    1=hllc
        """
        U_work = U.copy()
        fill_boundary_numba(U_work, ng)

        nx_tot, ny_tot, nvar = U_work.shape
        q = np.empty_like(U_work)
        cons_to_prim_numba(U_work, q, gamma)

        Fx = np.zeros((nx_tot + 1, ny_tot, nvar))
        Gy = np.zeros((nx_tot, ny_tot + 1, nvar))
        tmp = np.empty(4)

        if reconstruction_id == 0:
            # Minmod reconstruction: x-faces.
            for i in range(ng - 1, nx_tot - ng):
                for j in range(ng, ny_tot - ng):
                    qL0 = q[i, j, 0] + 0.5*minmod_scalar(q[i, j, 0] - q[i - 1, j, 0], q[i + 1, j, 0] - q[i, j, 0])
                    qL1 = q[i, j, 1] + 0.5*minmod_scalar(q[i, j, 1] - q[i - 1, j, 1], q[i + 1, j, 1] - q[i, j, 1])
                    qL2 = q[i, j, 2] + 0.5*minmod_scalar(q[i, j, 2] - q[i - 1, j, 2], q[i + 1, j, 2] - q[i, j, 2])
                    qL3 = q[i, j, 3] + 0.5*minmod_scalar(q[i, j, 3] - q[i - 1, j, 3], q[i + 1, j, 3] - q[i, j, 3])

                    qR0 = q[i + 1, j, 0] - 0.5*minmod_scalar(q[i + 1, j, 0] - q[i, j, 0], q[i + 2, j, 0] - q[i + 1, j, 0])
                    qR1 = q[i + 1, j, 1] - 0.5*minmod_scalar(q[i + 1, j, 1] - q[i, j, 1], q[i + 2, j, 1] - q[i + 1, j, 1])
                    qR2 = q[i + 1, j, 2] - 0.5*minmod_scalar(q[i + 1, j, 2] - q[i, j, 2], q[i + 2, j, 2] - q[i + 1, j, 2])
                    qR3 = q[i + 1, j, 3] - 0.5*minmod_scalar(q[i + 1, j, 3] - q[i, j, 3], q[i + 2, j, 3] - q[i + 1, j, 3])

                    compute_face_flux_numba(qL0, qL1, qL2, qL3, qR0, qR1, qR2, qR3, gamma, 0, flux_solver_id, tmp)
                    for n in range(4):
                        Fx[i + 1, j, n] = tmp[n]

            # Minmod reconstruction: y-faces.
            for i in range(ng, nx_tot - ng):
                for j in range(ng - 1, ny_tot - ng):
                    qL0 = q[i, j, 0] + 0.5*minmod_scalar(q[i, j, 0] - q[i, j - 1, 0], q[i, j + 1, 0] - q[i, j, 0])
                    qL1 = q[i, j, 1] + 0.5*minmod_scalar(q[i, j, 1] - q[i, j - 1, 1], q[i, j + 1, 1] - q[i, j, 1])
                    qL2 = q[i, j, 2] + 0.5*minmod_scalar(q[i, j, 2] - q[i, j - 1, 2], q[i, j + 1, 2] - q[i, j, 2])
                    qL3 = q[i, j, 3] + 0.5*minmod_scalar(q[i, j, 3] - q[i, j - 1, 3], q[i, j + 1, 3] - q[i, j, 3])

                    qR0 = q[i, j + 1, 0] - 0.5*minmod_scalar(q[i, j + 1, 0] - q[i, j, 0], q[i, j + 2, 0] - q[i, j + 1, 0])
                    qR1 = q[i, j + 1, 1] - 0.5*minmod_scalar(q[i, j + 1, 1] - q[i, j, 1], q[i, j + 2, 1] - q[i, j + 1, 1])
                    qR2 = q[i, j + 1, 2] - 0.5*minmod_scalar(q[i, j + 1, 2] - q[i, j, 2], q[i, j + 2, 2] - q[i, j + 1, 2])
                    qR3 = q[i, j + 1, 3] - 0.5*minmod_scalar(q[i, j + 1, 3] - q[i, j, 3], q[i, j + 2, 3] - q[i, j + 1, 3])

                    compute_face_flux_numba(qL0, qL1, qL2, qL3, qR0, qR1, qR2, qR3, gamma, 1, flux_solver_id, tmp)
                    for n in range(4):
                        Gy[i, j + 1, n] = tmp[n]

        else:
            eps = 1.0e-6
            # WENO-5 reconstruction: x-faces.
            for i in range(ng - 1, nx_tot - ng):
                for j in range(ng, ny_tot - ng):
                    qL0 = weno5_left_scalar(q[i - 2, j, 0], q[i - 1, j, 0], q[i, j, 0], q[i + 1, j, 0], q[i + 2, j, 0], eps)
                    qL1 = weno5_left_scalar(q[i - 2, j, 1], q[i - 1, j, 1], q[i, j, 1], q[i + 1, j, 1], q[i + 2, j, 1], eps)
                    qL2 = weno5_left_scalar(q[i - 2, j, 2], q[i - 1, j, 2], q[i, j, 2], q[i + 1, j, 2], q[i + 2, j, 2], eps)
                    qL3 = weno5_left_scalar(q[i - 2, j, 3], q[i - 1, j, 3], q[i, j, 3], q[i + 1, j, 3], q[i + 2, j, 3], eps)

                    qR0 = weno5_left_scalar(q[i + 3, j, 0], q[i + 2, j, 0], q[i + 1, j, 0], q[i, j, 0], q[i - 1, j, 0], eps)
                    qR1 = weno5_left_scalar(q[i + 3, j, 1], q[i + 2, j, 1], q[i + 1, j, 1], q[i, j, 1], q[i - 1, j, 1], eps)
                    qR2 = weno5_left_scalar(q[i + 3, j, 2], q[i + 2, j, 2], q[i + 1, j, 2], q[i, j, 2], q[i - 1, j, 2], eps)
                    qR3 = weno5_left_scalar(q[i + 3, j, 3], q[i + 2, j, 3], q[i + 1, j, 3], q[i, j, 3], q[i - 1, j, 3], eps)

                    compute_face_flux_numba(qL0, qL1, qL2, qL3, qR0, qR1, qR2, qR3, gamma, 0, flux_solver_id, tmp)
                    for n in range(4):
                        Fx[i + 1, j, n] = tmp[n]

            # WENO-5 reconstruction: y-faces.
            for i in range(ng, nx_tot - ng):
                for j in range(ng - 1, ny_tot - ng):
                    qL0 = weno5_left_scalar(q[i, j - 2, 0], q[i, j - 1, 0], q[i, j, 0], q[i, j + 1, 0], q[i, j + 2, 0], eps)
                    qL1 = weno5_left_scalar(q[i, j - 2, 1], q[i, j - 1, 1], q[i, j, 1], q[i, j + 1, 1], q[i, j + 2, 1], eps)
                    qL2 = weno5_left_scalar(q[i, j - 2, 2], q[i, j - 1, 2], q[i, j, 2], q[i, j + 1, 2], q[i, j + 2, 2], eps)
                    qL3 = weno5_left_scalar(q[i, j - 2, 3], q[i, j - 1, 3], q[i, j, 3], q[i, j + 1, 3], q[i, j + 2, 3], eps)

                    qR0 = weno5_left_scalar(q[i, j + 3, 0], q[i, j + 2, 0], q[i, j + 1, 0], q[i, j, 0], q[i, j - 1, 0], eps)
                    qR1 = weno5_left_scalar(q[i, j + 3, 1], q[i, j + 2, 1], q[i, j + 1, 1], q[i, j, 1], q[i, j - 1, 1], eps)
                    qR2 = weno5_left_scalar(q[i, j + 3, 2], q[i, j + 2, 2], q[i, j + 1, 2], q[i, j, 2], q[i, j - 1, 2], eps)
                    qR3 = weno5_left_scalar(q[i, j + 3, 3], q[i, j + 2, 3], q[i, j + 1, 3], q[i, j, 3], q[i, j - 1, 3], eps)

                    compute_face_flux_numba(qL0, qL1, qL2, qL3, qR0, qR1, qR2, qR3, gamma, 1, flux_solver_id, tmp)
                    for n in range(4):
                        Gy[i, j + 1, n] = tmp[n]

        rhs = np.zeros_like(U_work)
        for i in range(ng, nx_tot - ng):
            for j in range(ng, ny_tot - ng):
                for n in range(4):
                    rhs[i, j, n] = -(
                        (Fx[i + 1, j, n] - Fx[i, j, n]) / dx
                        + (Gy[i, j + 1, n] - Gy[i, j, n]) / dy
                    )

        return rhs
else:
    compute_rhs_numba = None
