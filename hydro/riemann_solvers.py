"""
This script contains functions for approximate Riemann solvers (HLL and HLLC)
"""

import numpy as np

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    njit = None

from .prim2con import prim_to_cons_1d
from .con2prim import enforce_primitive_floor
from .fluxes import euler_flux_from_prim


def hll_flux(q_L, q_R, gamma=1.4, direction="x"):
    """HLL approximate Riemann solver"""
    q_L = enforce_primitive_floor(q_L)
    q_R = enforce_primitive_floor(q_R)

    rho_L, u_L, v_L, p_L = q_L
    rho_R, u_R, v_R, p_R = q_R

    if direction == "x":
        un_L, un_R = u_L, u_R
    elif direction == "y":
        un_L, un_R = v_L, v_R
    else:
        raise ValueError("direction must be 'x' or 'y'")

    c_L = np.sqrt(gamma * p_L / rho_L)
    c_R = np.sqrt(gamma * p_R / rho_R)

    S_L = min(un_L - c_L, un_R - c_R)
    S_R = max(un_L + c_L, un_R + c_R)

    F_L = euler_flux_from_prim(q_L, gamma, direction)
    F_R = euler_flux_from_prim(q_R, gamma, direction)

    U_L = prim_to_cons_1d(q_L, gamma)
    U_R = prim_to_cons_1d(q_R, gamma)

    if S_L >= 0.0:
        return F_L
    if S_R <= 0.0:
        return F_R

    return (S_R*F_L - S_L*F_R + S_L*S_R*(U_R - U_L)) / (S_R - S_L)


def hllc_flux(q_L, q_R, gamma=1.4, direction="x"):
    """HLLC approximate Riemann solver"""
    q_L = enforce_primitive_floor(q_L)
    q_R = enforce_primitive_floor(q_R)

    rho_L, u_L, v_L, p_L = q_L
    rho_R, u_R, v_R, p_R = q_R

    if direction == "x":
        un_L, ut_L = u_L, v_L
        un_R, ut_R = u_R, v_R
    elif direction == "y":
        un_L, ut_L = v_L, u_L
        un_R, ut_R = v_R, u_R
    else:
        raise ValueError("direction must be 'x' or 'y'")

    U_L = prim_to_cons_1d(q_L, gamma)
    U_R = prim_to_cons_1d(q_R, gamma)

    F_L = euler_flux_from_prim(q_L, gamma, direction)
    F_R = euler_flux_from_prim(q_R, gamma, direction)

    E_L = U_L[3]
    E_R = U_R[3]

    c_L = np.sqrt(gamma * p_L / rho_L)
    c_R = np.sqrt(gamma * p_R / rho_R)

    S_L = min(un_L - c_L, un_R - c_R)
    S_R = max(un_L + c_L, un_R + c_R)

    denom = rho_L * (S_L - un_L) - rho_R * (S_R - un_R)
    if abs(denom) < 1.0e-14:
        return hll_flux(q_L, q_R, gamma, direction)

    S_star = (
        p_R - p_L
        + rho_L * un_L * (S_L - un_L)
        - rho_R * un_R * (S_R - un_R)
    ) / denom

    def star_state(rho, un, ut, p, E, S):
        fac = rho * (S - un) / (S - S_star)
        E_star = fac * (
            E / rho
            + (S_star - un) * (S_star + p / (rho * (S - un)))
        )

        if direction == "x":
            return np.array([fac, fac*S_star, fac*ut, E_star])

        return np.array([fac, fac*ut, fac*S_star, E_star])

    U_star_L = star_state(rho_L, un_L, ut_L, p_L, E_L, S_L)
    U_star_R = star_state(rho_R, un_R, ut_R, p_R, E_R, S_R)

    if 0.0 <= S_L:
        return F_L
    if S_L <= 0.0 <= S_star:
        return F_L + S_L * (U_star_L - U_L)
    if S_star <= 0.0 <= S_R:
        return F_R + S_R * (U_star_R - U_R)
    return F_R


def compute_face_flux(q_L, q_R, gamma, direction, flux_solver):
    if flux_solver == "hll":
        return hll_flux(q_L, q_R, gamma, direction)
    if flux_solver == "hllc":
        return hllc_flux(q_L, q_R, gamma, direction)
    raise ValueError("flux_solver must be 'hll' or 'hllc'")


if NUMBA_AVAILABLE:
    @njit(cache=True)
    def hll_flux_numba(qL0, qL1, qL2, qL3, qR0, qR1, qR2, qR3, gamma, direction_id, Fout):
        rho_L = qL0 if qL0 > 1.0e-12 else 1.0e-12
        u_L = qL1
        v_L = qL2
        p_L = qL3 if qL3 > 1.0e-12 else 1.0e-12
        rho_R = qR0 if qR0 > 1.0e-12 else 1.0e-12
        u_R = qR1
        v_R = qR2
        p_R = qR3 if qR3 > 1.0e-12 else 1.0e-12

        E_L = p_L/(gamma - 1.0) + 0.5*rho_L*(u_L*u_L + v_L*v_L)
        E_R = p_R/(gamma - 1.0) + 0.5*rho_R*(u_R*u_R + v_R*v_R)

        if direction_id == 0:
            un_L = u_L
            un_R = u_R
            FL0 = rho_L*u_L
            FL1 = rho_L*u_L*u_L + p_L
            FL2 = rho_L*u_L*v_L
            FL3 = (E_L + p_L)*u_L
            FR0 = rho_R*u_R
            FR1 = rho_R*u_R*u_R + p_R
            FR2 = rho_R*u_R*v_R
            FR3 = (E_R + p_R)*u_R
        else:
            un_L = v_L
            un_R = v_R
            FL0 = rho_L*v_L
            FL1 = rho_L*u_L*v_L
            FL2 = rho_L*v_L*v_L + p_L
            FL3 = (E_L + p_L)*v_L
            FR0 = rho_R*v_R
            FR1 = rho_R*u_R*v_R
            FR2 = rho_R*v_R*v_R + p_R
            FR3 = (E_R + p_R)*v_R

        c_L = np.sqrt(gamma*p_L/rho_L)
        c_R = np.sqrt(gamma*p_R/rho_R)
        SL = min(un_L - c_L, un_R - c_R)
        SR = max(un_L + c_L, un_R + c_R)

        if SL >= 0.0:
            Fout[0] = FL0; Fout[1] = FL1; Fout[2] = FL2; Fout[3] = FL3
        elif SR <= 0.0:
            Fout[0] = FR0; Fout[1] = FR1; Fout[2] = FR2; Fout[3] = FR3
        else:
            UL0 = rho_L; UL1 = rho_L*u_L; UL2 = rho_L*v_L; UL3 = E_L
            UR0 = rho_R; UR1 = rho_R*u_R; UR2 = rho_R*v_R; UR3 = E_R
            den = SR - SL
            Fout[0] = (SR*FL0 - SL*FR0 + SL*SR*(UR0 - UL0))/den
            Fout[1] = (SR*FL1 - SL*FR1 + SL*SR*(UR1 - UL1))/den
            Fout[2] = (SR*FL2 - SL*FR2 + SL*SR*(UR2 - UL2))/den
            Fout[3] = (SR*FL3 - SL*FR3 + SL*SR*(UR3 - UL3))/den

    @njit(cache=True)
    def hllc_flux_numba(qL0, qL1, qL2, qL3, qR0, qR1, qR2, qR3, gamma, direction_id, Fout):
        rho_L = qL0 if qL0 > 1.0e-12 else 1.0e-12
        u_L = qL1
        v_L = qL2
        p_L = qL3 if qL3 > 1.0e-12 else 1.0e-12
        rho_R = qR0 if qR0 > 1.0e-12 else 1.0e-12
        u_R = qR1
        v_R = qR2
        p_R = qR3 if qR3 > 1.0e-12 else 1.0e-12

        E_L = p_L/(gamma - 1.0) + 0.5*rho_L*(u_L*u_L + v_L*v_L)
        E_R = p_R/(gamma - 1.0) + 0.5*rho_R*(u_R*u_R + v_R*v_R)

        if direction_id == 0:
            un_L = u_L; ut_L = v_L
            un_R = u_R; ut_R = v_R
            FL0 = rho_L*u_L
            FL1 = rho_L*u_L*u_L + p_L
            FL2 = rho_L*u_L*v_L
            FL3 = (E_L + p_L)*u_L
            FR0 = rho_R*u_R
            FR1 = rho_R*u_R*u_R + p_R
            FR2 = rho_R*u_R*v_R
            FR3 = (E_R + p_R)*u_R
        else:
            un_L = v_L; ut_L = u_L
            un_R = v_R; ut_R = u_R
            FL0 = rho_L*v_L
            FL1 = rho_L*u_L*v_L
            FL2 = rho_L*v_L*v_L + p_L
            FL3 = (E_L + p_L)*v_L
            FR0 = rho_R*v_R
            FR1 = rho_R*u_R*v_R
            FR2 = rho_R*v_R*v_R + p_R
            FR3 = (E_R + p_R)*v_R

        c_L = np.sqrt(gamma*p_L/rho_L)
        c_R = np.sqrt(gamma*p_R/rho_R)
        SL = min(un_L - c_L, un_R - c_R)
        SR = max(un_L + c_L, un_R + c_R)

        denom = rho_L*(SL - un_L) - rho_R*(SR - un_R)
        if abs(denom) < 1.0e-14:
            hll_flux_numba(qL0, qL1, qL2, qL3, qR0, qR1, qR2, qR3, gamma, direction_id, Fout)
            return

        Sstar = (p_R - p_L + rho_L*un_L*(SL - un_L) - rho_R*un_R*(SR - un_R)) / denom

        if 0.0 <= SL:
            Fout[0] = FL0; Fout[1] = FL1; Fout[2] = FL2; Fout[3] = FL3
        elif SL <= 0.0 <= Sstar:
            fac = rho_L*(SL - un_L)/(SL - Sstar)
            E_star = fac*(E_L/rho_L + (Sstar - un_L)*(Sstar + p_L/(rho_L*(SL - un_L))))
            if direction_id == 0:
                US0 = fac; US1 = fac*Sstar; US2 = fac*ut_L; US3 = E_star
            else:
                US0 = fac; US1 = fac*ut_L; US2 = fac*Sstar; US3 = E_star
            Fout[0] = FL0 + SL*(US0 - rho_L)
            Fout[1] = FL1 + SL*(US1 - rho_L*u_L)
            Fout[2] = FL2 + SL*(US2 - rho_L*v_L)
            Fout[3] = FL3 + SL*(US3 - E_L)
        elif Sstar <= 0.0 <= SR:
            fac = rho_R*(SR - un_R)/(SR - Sstar)
            E_star = fac*(E_R/rho_R + (Sstar - un_R)*(Sstar + p_R/(rho_R*(SR - un_R))))
            if direction_id == 0:
                US0 = fac; US1 = fac*Sstar; US2 = fac*ut_R; US3 = E_star
            else:
                US0 = fac; US1 = fac*ut_R; US2 = fac*Sstar; US3 = E_star
            Fout[0] = FR0 + SR*(US0 - rho_R)
            Fout[1] = FR1 + SR*(US1 - rho_R*u_R)
            Fout[2] = FR2 + SR*(US2 - rho_R*v_R)
            Fout[3] = FR3 + SR*(US3 - E_R)
        else:
            Fout[0] = FR0; Fout[1] = FR1; Fout[2] = FR2; Fout[3] = FR3

    @njit(cache=True)
    def compute_face_flux_numba(qL0, qL1, qL2, qL3, qR0, qR1, qR2, qR3, gamma, direction_id, flux_solver_id, Fout):
        # flux_solver_id: 0=hll, 1=hllc
        if flux_solver_id == 0:
            hll_flux_numba(qL0, qL1, qL2, qL3, qR0, qR1, qR2, qR3, gamma, direction_id, Fout)
        else:
            hllc_flux_numba(qL0, qL1, qL2, qL3, qR0, qR1, qR2, qR3, gamma, direction_id, Fout)
else:
    hll_flux_numba = None
    hllc_flux_numba = None
    compute_face_flux_numba = None
