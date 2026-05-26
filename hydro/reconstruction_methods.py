"""
Here we define the different reconstruction methods to be chosen from. Right now
there is a minmod method (1st order ish) and a 5th order WENO method
"""

import numpy as np

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:  
    NUMBA_AVAILABLE = False
    njit = None


def minmod(a, b):
    """Component minmod slope limiter."""
    same_sign = (a * b) > 0.0
    return np.where(same_sign, np.where(np.abs(a) < np.abs(b), a, b), 0.0)


def compute_limited_slopes(q):
    """Return minmod limited primitive variable slopes in x and y."""
    dq_x = np.zeros_like(q)
    dq_y = np.zeros_like(q)

    dq_x[1:-1, :, :] = minmod(
        q[1:-1, :, :] - q[:-2, :, :],
        q[2:, :, :] - q[1:-1, :, :],
    )

    dq_y[:, 1:-1, :] = minmod(
        q[:, 1:-1, :] - q[:, :-2, :],
        q[:, 2:, :] - q[:, 1:-1, :],
    )

    return dq_x, dq_y


def weno5_left_state_1d(qm2, qm1, q0, qp1, qp2, eps=1.0e-6):
    """Fifth-order WENO left state at i+1/2 from cell-centered values."""
    
    # Jiang-Shu smoothness indicators
    beta0 = (13.0/12.0)*(qm2 - 2.0*qm1 + q0)**2 + 0.25*(qm2 - 4.0*qm1 + 3.0*q0)**2
    beta1 = (13.0/12.0)*(qm1 - 2.0*q0 + qp1)**2 + 0.25*(qm1 - qp1)**2
    beta2 = (13.0/12.0)*(q0 - 2.0*qp1 + qp2)**2 + 0.25*(3.0*q0 - 4.0*qp1 + qp2)**2 #equation 3.2 in https://www.sciencedirect.com/science/article/pii/S0021999196901308

    # Optimal linear weights
    d0, d1, d2 = 0.1, 0.6, 0.3 #table 2 in https://www.sciencedirect.com/science/article/pii/S0021999196901308
    
    # Nonlinear WENO weights
    a0 = d0 / (eps + beta0)**2
    a1 = d1 / (eps + beta1)**2
    a2 = d2 / (eps + beta2)**2
    asum = a0 + a1 + a2

    w0 = a0 / asum
    w1 = a1 / asum
    w2 = a2 / asum
    
    # Three third order candidate reconstructions
    p0 = (1.0/3.0)*qm2 - (7.0/6.0)*qm1 + (11.0/6.0)*q0
    p1 = -(1.0/6.0)*qm1 + (5.0/6.0)*q0 + (1.0/3.0)*qp1
    p2 = (1.0/3.0)*q0 + (5.0/6.0)*qp1 - (1.0/6.0)*qp2   #table 1 in https://www.sciencedirect.com/science/article/pii/S0021999196901308

    return w0*p0 + w1*p1 + w2*p2


def weno5_right_state_1d(qm1, q0, qp1, qp2, qp3, eps=1.0e-6):
    """Fifth-order WENO right state at i+1/2, obtained by reflection."""
    return weno5_left_state_1d(qp3, qp2, qp1, q0, qm1, eps=eps)


def weno5_face_states_x(q, ng, eps=1.0e-6):
    """Return WENO-5 left/right states at x-faces."""
    nx_tot, ny_tot, nvar = q.shape
    qL_x = np.zeros((nx_tot + 1, ny_tot, nvar))
    qR_x = np.zeros((nx_tot + 1, ny_tot, nvar))

    for i in range(ng - 1, nx_tot - ng):
        for j in range(ng, ny_tot - ng):
            if i - 2 < 0 or i + 3 >= nx_tot:
                qL_x[i + 1, j, :] = q[i, j, :]
                qR_x[i + 1, j, :] = q[i + 1, j, :]
            else:
                qL_x[i + 1, j, :] = weno5_left_state_1d(
                    q[i - 2, j, :], q[i - 1, j, :], q[i, j, :],
                    q[i + 1, j, :], q[i + 2, j, :], eps=eps,
                )
                qR_x[i + 1, j, :] = weno5_right_state_1d(
                    q[i - 1, j, :], q[i, j, :], q[i + 1, j, :],
                    q[i + 2, j, :], q[i + 3, j, :], eps=eps,
                )

    return qL_x, qR_x


def weno5_face_states_y(q, ng, eps=1.0e-6):
    """Return WENO-5 left/right states at y-faces."""
    nx_tot, ny_tot, nvar = q.shape
    qL_y = np.zeros((nx_tot, ny_tot + 1, nvar))
    qR_y = np.zeros((nx_tot, ny_tot + 1, nvar))

    for i in range(ng, nx_tot - ng):
        for j in range(ng - 1, ny_tot - ng):
            if j - 2 < 0 or j + 3 >= ny_tot:
                qL_y[i, j + 1, :] = q[i, j, :]
                qR_y[i, j + 1, :] = q[i, j + 1, :]
            else:
                qL_y[i, j + 1, :] = weno5_left_state_1d(
                    q[i, j - 2, :], q[i, j - 1, :], q[i, j, :],
                    q[i, j + 1, :], q[i, j + 2, :], eps=eps,
                )
                qR_y[i, j + 1, :] = weno5_right_state_1d(
                    q[i, j - 1, :], q[i, j, :], q[i, j + 1, :],
                    q[i, j + 2, :], q[i, j + 3, :], eps=eps,
                )

    return qL_y, qR_y


if NUMBA_AVAILABLE:
    @njit(cache=True)
    def minmod_scalar(a, b):
        if a*b <= 0.0:
            return 0.0
        if abs(a) < abs(b):
            return a
        return b

    @njit(cache=True)
    def weno5_left_scalar(qm2, qm1, q0, qp1, qp2, eps):
        beta0 = (13.0/12.0)*(qm2 - 2.0*qm1 + q0)**2 + 0.25*(qm2 - 4.0*qm1 + 3.0*q0)**2
        beta1 = (13.0/12.0)*(qm1 - 2.0*q0 + qp1)**2 + 0.25*(qm1 - qp1)**2
        beta2 = (13.0/12.0)*(q0 - 2.0*qp1 + qp2)**2 + 0.25*(3.0*q0 - 4.0*qp1 + qp2)**2

        a0 = 0.1 / (eps + beta0)**2
        a1 = 0.6 / (eps + beta1)**2
        a2 = 0.3 / (eps + beta2)**2
        asum = a0 + a1 + a2

        w0 = a0 / asum
        w1 = a1 / asum
        w2 = a2 / asum

        p0 = (1.0/3.0)*qm2 - (7.0/6.0)*qm1 + (11.0/6.0)*q0
        p1 = -(1.0/6.0)*qm1 + (5.0/6.0)*q0 + (1.0/3.0)*qp1
        p2 = (1.0/3.0)*q0 + (5.0/6.0)*qp1 - (1.0/6.0)*qp2

        return w0*p0 + w1*p1 + w2*p2
else:
    minmod_scalar = None
    weno5_left_scalar = None
