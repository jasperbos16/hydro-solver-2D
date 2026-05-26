"""
Script for setting up boundary conditions. Right now I only implented periodic
boundary conditions in x and y

"""

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:  
    NUMBA_AVAILABLE = False
    njit = None


def fill_boundary(U, ng):
    """Periodic boundary conditions in x and y."""
    U[:ng, :, :] = U[-2*ng:-ng, :, :]
    U[-ng:, :, :] = U[ng:2*ng, :, :]

    U[:, :ng, :] = U[:, -2*ng:-ng, :]
    U[:, -ng:, :] = U[:, ng:2*ng, :]


if NUMBA_AVAILABLE:
    @njit(cache=True)
    def fill_boundary_numba(U, ng):
        """Numba version of periodic boundary conditions."""
        nx_tot, ny_tot, nvar = U.shape

        # x-direction ghost cells
        for i in range(ng):
            src_left = nx_tot - 2*ng + i
            src_right = ng + i
            for j in range(ny_tot):
                for n in range(nvar):
                    U[i, j, n] = U[src_left, j, n]
                    U[nx_tot - ng + i, j, n] = U[src_right, j, n]

        # y-direction ghost cells
        for i in range(nx_tot):
            for j in range(ng):
                src_bottom = ny_tot - 2*ng + j
                src_top = ng + j
                for n in range(nvar):
                    U[i, j, n] = U[i, src_bottom, n]
                    U[i, ny_tot - ng + j, n] = U[i, src_top, n]
else:
    fill_boundary_numba = None
