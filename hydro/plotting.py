"""
This script defines functions that save 1D slices and 2D heatmaps of the primitive variables
and vorticity. 
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from .con2prim import cons_to_prim
from .diagnostics import compute_vorticity


def save_solution_frame(
    U, gamma, ng, xmin, xmax, ymin, ymax,
    step, t, output_dir,
    density_cmap="viridis",
    pressure_cmap="turbo",
    u_cmap="RdBu_r",
    v_cmap="RdBu_r",
    vorticity_cmap="RdYlBu_r",
    density_vmin=None,
    density_vmax=None,
    pressure_vmin=None,
    pressure_vmax=None,
    u_vmin=None,
    u_vmax=None,
    v_vmin=None,
    v_vmax=None,
    vorticity_vmin=None,
    vorticity_vmax=None,
):
    """Save density, pressure, u, v, and vorticity heatmaps."""
    gridfunctions_dir = os.path.join(output_dir, "2D_gridfunctions")
    
    density_dir = os.path.join(gridfunctions_dir, "density")
    pressure_dir = os.path.join(gridfunctions_dir, "pressure")
    u_dir = os.path.join(gridfunctions_dir, "u")
    v_dir = os.path.join(gridfunctions_dir, "v")
    vorticity_dir = os.path.join(gridfunctions_dir, "vorticity")

    for folder in [density_dir, pressure_dir, u_dir, v_dir, vorticity_dir]:
        os.makedirs(folder, exist_ok=True)

    q = cons_to_prim(U, gamma)
    rho = q[ng:-ng, ng:-ng, 0]
    u = q[ng:-ng, ng:-ng, 1]
    v = q[ng:-ng, ng:-ng, 2]
    p = q[ng:-ng, ng:-ng, 3]

    nx, ny = u.shape
    dx_plot = (xmax - xmin) / nx
    dy_plot = (ymax - ymin) / ny
    omega = compute_vorticity(u, v, dx_plot, dy_plot)

    def save_field(field, folder, filename, cmap, vmin, vmax, label, title_name):
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(
            field.T,
            origin="lower",
            extent=[xmin, xmax, ymin, ymax],
            aspect="equal",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        fig.colorbar(im, ax=ax, label=label)
        ax.set_title(f"{title_name}, step={step}, t={t:.5e}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.tight_layout()
        fig.savefig(os.path.join(folder, filename), dpi=150)
        plt.close(fig)

    save_field(rho, density_dir, f"density_{step:05d}.png", density_cmap,
               density_vmin, density_vmax, r"$\rho$", "density")
    save_field(p, pressure_dir, f"pressure_{step:05d}.png", pressure_cmap,
               pressure_vmin, pressure_vmax, r"$p$", "pressure")
    save_field(u, u_dir, f"u_{step:05d}.png", u_cmap,
               u_vmin, u_vmax, r"$u$", "x-velocity u")
    save_field(v, v_dir, f"v_{step:05d}.png", v_cmap,
               v_vmin, v_vmax, r"$v$", "y-velocity v")
    save_field(omega, vorticity_dir, f"vorticity_{step:05d}.png", vorticity_cmap,
               vorticity_vmin, vorticity_vmax,
               r"$\omega_z = \partial v/\partial x - \partial u/\partial y$",
               "vorticity")


def save_1d_slices(
    U,
    gamma,
    ng,
    x,
    y,
    output_dir,
    basename="slices_final",
    diagonal_tol=None,
):
    """
    Here we save 1D slices of:
        x = 0
        y = 0
        y = x  
    Variables saved:
      rho, u, v, p
    """
    q = cons_to_prim(U, gamma)

    rho = q[ng:-ng, ng:-ng, 0]
    u = q[ng:-ng, ng:-ng, 1]
    v = q[ng:-ng, ng:-ng, 2]
    p = q[ng:-ng, ng:-ng, 3]

    x_phys = x[ng:-ng]
    y_phys = y[ng:-ng]

    dx = x_phys[1] - x_phys[0]
    dy = y_phys[1] - y_phys[0]

    # x=0 and y=0 slices
    
    i0 = np.argmin(np.abs(x_phys))
    j0 = np.argmin(np.abs(y_phys))

    slices_dir = os.path.join(output_dir, "1D_slices")
    os.makedirs(slices_dir, exist_ok=True)

    file_x0 = os.path.join(slices_dir, f"{basename}_x0.csv")
    file_y0 = os.path.join(slices_dir, f"{basename}_y0.csv")

    # x = 0 slice
    np.savetxt(
        file_x0,
        np.column_stack((
            y_phys,
            rho[i0, :],
            u[i0, :],
            v[i0, :],
            p[i0, :],
        )),
        delimiter=",",
        header="y,rho,u,v,p",
        comments="",
    )

    # y = 0 slice
    np.savetxt(
        file_y0,
        np.column_stack((
            x_phys,
            rho[:, j0],
            u[:, j0],
            v[:, j0],
            p[:, j0],
        )),
        delimiter=",",
        header="x,rho,u,v,p",
        comments="",
    )

    print(f"Saved x=0 slice to {file_x0}")
    print(f"Saved y=0 slice to {file_y0}")

    #diagonal slice y = x

    X, Y = np.meshgrid(x_phys, y_phys, indexing="ij")

    # default tolerance of half a grid diagonal
    if diagonal_tol is None:
        diagonal_tol = 0.5 * np.sqrt(dx*dx + dy*dy)

    # delect grid cells whose centers lie close to y = x
    mask = np.abs(Y - X) < diagonal_tol

    x_diag = X[mask]
    y_diag = Y[mask]
    r_diag = np.sqrt(x_diag**2 + y_diag**2)
    
    # Give negative radius to points in the lower-left quadrant.
    negative_mask = (x_diag < 0.0) & (y_diag < 0.0)
    r_diag[negative_mask] *= -1.0
    
    rho_diag = rho[mask]
    u_diag = u[mask]
    v_diag = v[mask]
    p_diag = p[mask]

    # Sort by radius
    order = np.argsort(r_diag)

    x_diag = x_diag[order]
    y_diag = y_diag[order]
    r_diag = r_diag[order]
    rho_diag = rho_diag[order]
    u_diag = u_diag[order]
    v_diag = v_diag[order]
    p_diag = p_diag[order]

    file_diag = os.path.join(
        slices_dir,
        f"{basename}_diag_y_eq_x.csv",
    )

    np.savetxt(
        file_diag,
        np.column_stack((
            x_diag,
            y_diag,
            r_diag,
            rho_diag,
            u_diag,
            v_diag,
            p_diag,
        )),
        delimiter=",",
        header="x,y,r,rho,u,v,p",
        comments="",
    )

    print(f"Saved diagonal y=x slice to {file_diag}")

    # plot showing which cells were selected for diagonal plot


    file_mask = os.path.join(
        slices_dir,
        f"{basename}_diag_y_eq_x_mask.png",
    )

    # 0 = not selected, 1 = selected
    mask_plot = mask.astype(float)

    fig, ax = plt.subplots(figsize=(6, 5))

    cmap = ListedColormap(["yellow", "red"])

    im = ax.imshow(
        mask_plot.T,
        origin="lower",
        extent=[x_phys[0], x_phys[-1], y_phys[0], y_phys[-1]],
        aspect="equal",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )

    ax.plot(
        [x_phys[0], x_phys[-1]],
        [x_phys[0], x_phys[-1]],
        "k--",
        linewidth=1.0,
        label=r"$y=x$",
    )

    ax.set_title("Diagonal slice selection: red = selected")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(file_mask, dpi=150)
    plt.close(fig)

    print(f"Saved diagonal selection mask to {file_mask}")
    
    
    