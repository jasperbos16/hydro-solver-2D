"""
Closed-form Sedov--Taylor blast-wave profiles following Kamm (2000).

This script evaluates the standard/vacuum closed-form branch using V as the
independent similarity variable, computes the energy normalization alpha, and
returns physical profiles rho(r,t), p(r,t), and v(r,t).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad


# -----------------------------------------------------------------------------
# Sedov constants and similarity variables
# -----------------------------------------------------------------------------

def alpha_exponents(gamma, omega, dim):
    den = 2.0 * (gamma - 1.0) + dim - gamma * omega
    a0 = 2.0 / (dim + 2.0 - omega)
    a2 = -(gamma - 1.0) / den
    a1 = ((dim + 2.0 - omega) * gamma / (2.0 + dim * (gamma - 1.0))) * (
        2.0 * (dim * (2.0 - gamma) - omega) / (gamma * (dim + 2.0 - omega) ** 2)
        - a2
    )
    a3 = (dim - omega) / den
    a4 = ((dim + 2.0 - omega) * (dim - omega) / (dim * (2.0 - gamma) - omega)) * a1
    a5 = (omega * (1.0 + gamma) - 2.0 * dim) / (dim * (2.0 - gamma) - omega)
    return a0, a1, a2, a3, a4, a5


def sedov_coefficients(gamma, omega, dim):
    a = (dim + 2.0 - omega) * (gamma + 1.0) / 4.0
    b = (gamma + 1.0) / (gamma - 1.0)
    c = (dim + 2.0 - omega) * gamma / 2.0
    d = ((dim + 2.0 - omega) * (gamma + 1.0)) / (
        (dim + 2.0 - omega) * (gamma + 1.0) - 2.0 * (2.0 + dim * (gamma - 1.0))
    )
    e = (2.0 + dim * (gamma - 1.0)) / 2.0
    return a, b, c, d, e


def V_origin(gamma, omega, dim):
    return 2.0 / ((dim + 2.0 - omega) * gamma)


def V_shock(gamma, omega, dim):
    return 4.0 / ((dim + 2.0 - omega) * (gamma + 1.0))


def x_values(gamma, omega, dim, V):
    a, b, c, d, e = sedov_coefficients(gamma, omega, dim)
    x1 = a * V
    x2 = b * (c * V - 1.0)
    x3 = d * (1.0 - e * V)
    x4 = b * (1.0 - (c / gamma) * V)
    return x1, x2, x3, x4


def similarity_profiles(gamma, omega, dim, V):
    """Return lambda, f=v/v2, g=rho/rho2, h=p/p2 for a given V."""
    a0, a1, a2, a3, a4, a5 = alpha_exponents(gamma, omega, dim)
    x1, x2, x3, x4 = x_values(gamma, omega, dim, V)

    lam = x1**(-a0) * x2**(-a2) * x3**(-a1)
    f = x1 * lam
    g = x1**(a0 * omega) * x2**(a3 + a2 * omega) * x3**(a4 + a1 * omega) * x4**a5
    h = x1**(a0 * dim) * x3**(a4 + a1 * (omega - 2.0)) * x4**(1.0 + a5)
    return lam, f, g, h


# -----------------------------------------------------------------------------
# Energy integrals and normalization
# -----------------------------------------------------------------------------

def _log_lambda_derivative_factor(gamma, omega, dim, V):
    a0, a1, a2, *_ = alpha_exponents(gamma, omega, dim)
    _, _, c, _, e = sedov_coefficients(gamma, omega, dim)
    return a0 / V + a2 * c / (c * V - 1.0) - a1 * e / (1.0 - e * V)


def integrand_J1(gamma, omega, dim, V):
    a0, a1, a2, a3, a4, a5 = alpha_exponents(gamma, omega, dim)
    x1, x2, x3, x4 = x_values(gamma, omega, dim, V)

    jac = _log_lambda_derivative_factor(gamma, omega, dim, V)
    base = (x1**a0 * x2**a2 * x3**a1) ** (-(dim + 2.0 - omega))
    rest = x2**a3 * x3**a4 * x4**a5
    return -((gamma + 1.0) / (gamma - 1.0)) * V**2 * jac * base * rest


def integrand_J2(gamma, omega, dim, V):
    a0, a1, a2, a3, a4, a5 = alpha_exponents(gamma, omega, dim)
    _, _, c, _, _ = sedov_coefficients(gamma, omega, dim)
    x1, x2, x3, x4 = x_values(gamma, omega, dim, V)

    jac = _log_lambda_derivative_factor(gamma, omega, dim, V)
    base = (x1**a0 * x2**a2 * x3**a1) ** (-(dim + 2.0 - omega))
    rest = x2**a3 * x3**a4 * x4**a5
    pressure_factor = (c * V - gamma) / (1.0 - c * V)
    return -((gamma + 1.0) / (2.0 * gamma)) * V**2 * pressure_factor * jac * base * rest


def geometry_factor(dim):
    if dim == 1:
        return 1.0
    if dim in (2, 3):
        return np.pi
    raise ValueError("dim must be 1, 2, or 3")


def compute_J1_J2(gamma, omega, dim, epsabs=1e-10, epsrel=1e-10):
    V0 = V_origin(gamma, omega, dim)
    V2 = V_shock(gamma, omega, dim)

    # The lower limit is an integrable singular point. Start slightly above it.
    V_start = V0 + 1.0e-10 * (V2 - V0)

    J1, J1_err = quad(
        lambda V: integrand_J1(gamma, omega, dim, V),
        V_start,
        V2,
        epsabs=epsabs,
        epsrel=epsrel,
        limit=500,
    )
    J2, J2_err = quad(
        lambda V: integrand_J2(gamma, omega, dim, V),
        V_start,
        V2,
        epsabs=epsabs,
        epsrel=epsrel,
        limit=500,
    )
    return J1, J2, J1_err, J2_err


def compute_alpha(gamma, omega, dim):
    J1, J2, _, _ = compute_J1_J2(gamma, omega, dim)
    geom = geometry_factor(dim)
    I1 = 2.0 ** (dim - 2.0) * geom * J1
    I2 = 2.0 ** (dim - 1.0) / (gamma - 1.0) * geom * J2
    return I1 + I2


# -----------------------------------------------------------------------------
# Physical shock state and profiles
# -----------------------------------------------------------------------------

def shock_radius(gamma, omega, dim, alpha, E0, A, t):
    return ((E0 * t**2) / (A * alpha)) ** (1.0 / (dim + 2.0 - omega))


def postshock_state(gamma, omega, dim, alpha, E0, A, t):
    scale = E0 / (A * alpha)
    power = dim + 2.0 - omega

    v2 = 4.0 / ((gamma + 1.0) * power) * scale ** (1.0 / power) * t ** ((omega - dim) / power)
    rho2 = (gamma + 1.0) / (gamma - 1.0) * A * scale ** (-omega / power) * t ** (-2.0 * omega / power)
    p2 = 8.0 / ((gamma + 1.0) * power**2) * A * scale ** ((2.0 - omega) / power) * t ** (-2.0 * dim / power)
    return rho2, p2, v2


def build_similarity_table(gamma, omega, dim, npts=20000):
    V0 = V_origin(gamma, omega, dim)
    V2 = V_shock(gamma, omega, dim)

    # Cluster near V0, where the profiles are steep/singular.
    s = np.linspace(1.0e-10, 1.0, npts)
    V = V0 + (V2 - V0) * s**4
    lam, f, g, h = similarity_profiles(gamma, omega, dim, V)

    good = np.isfinite(lam) & np.isfinite(f) & np.isfinite(g) & np.isfinite(h)
    lam, f, g, h = lam[good], f[good], g[good], h[good]

    order = np.argsort(lam)
    lam, f, g, h = lam[order], f[order], g[order], h[order]

    return (
        np.r_[0.0, lam, 1.0],
        np.r_[0.0, f, 1.0],
        np.r_[g[0], g, 1.0],
        np.r_[h[0], h, 1.0],
    )


def sedov_profiles(r, t, gamma=1.4, omega=0.0, dim=2, E0=1.0, A=1.0, p_ambient=0.0):
    """Return rho(r,t), p(r,t), v(r,t), shock_radius for the Sedov solution."""
    r = np.asarray(r, dtype=float)

    alpha = compute_alpha(gamma, omega, dim)
    rs = shock_radius(gamma, omega, dim, alpha, E0, A, t)
    rho2, p2, v2 = postshock_state(gamma, omega, dim, alpha, E0, A, t)

    rho = A * np.maximum(r, 1.0e-300) ** (-omega)
    p = np.full_like(r, p_ambient)
    v = np.zeros_like(r)

    inside = r <= rs
    if np.any(inside):
        lam_table, f_table, g_table, h_table = build_similarity_table(gamma, omega, dim)
        lam = np.clip(r[inside] / rs, 0.0, 1.0)

        rho[inside] = rho2 * np.interp(lam, lam_table, g_table)
        p[inside] = p2 * np.interp(lam, lam_table, h_table)
        v[inside] = v2 * np.interp(lam, lam_table, f_table)

    return rho, p, v, rs

# -----------------------------------------------------------------------------
# Simulation CSV loading and comparison plotting
# -----------------------------------------------------------------------------

from pathlib import Path


# User settings
REPO_DIR = Path("/Users/jasperbos/computational_astro/hydro_solver/repo")
SIMULATIONS_DIR = REPO_DIR / "simulations"

RESOLUTION = 128
T_COMPARE = 0.1
GAMMA = 1.4
OMEGA = 0.0
DIM = 2
E_BLAST = 1.0
RHO0 = 1.0
P_AMBIENT = 1.0e-10
RMIN=0.2
RMAX = 0.4

SIM_LABELS = {
    "minmod_hll": "HLL + PWL",
    "weno5_hll": "HLL + WENO5",
    "minmod_hllc": "HLLC + PWL",
    "weno5_hllc": "HLLC + WENO5",
}

def read_header_names(filename):
    with open(filename, "r") as f:
        header = f.readline().strip()
    header = header.split("#")[0].strip()
    return [name.strip() for name in header.split(",")]


def load_slice_csv(filename):
    names = read_header_names(filename)
    data = np.loadtxt(filename, delimiter=",", skiprows=1)
    data = np.atleast_2d(data)
    return {name: data[:, i] for i, name in enumerate(names)}


def get_slice_coordinate(columns):
    if "r" in columns:
        return columns["r"], "r"
    if "x" in columns:
        return columns["x"], "x"
    if "y" in columns:
        return columns["y"], "y"
    raise ValueError("CSV must contain one of: r, x, y")


def positive_slice_mask(columns, coord, coord_name):
    """Keep only the positive half of each stored 1D slice."""
    if coord_name == "x":
        return coord >= 0.0
    if coord_name == "y":
        return coord >= 0.0
    if "x" in columns and "y" in columns:
        # For diagonal slices, keep the quadrant with positive x and positive y.
        return (columns["x"] >= 0.0) & (columns["y"] >= 0.0)
    return coord >= 0.0


def positive_plot_coordinate(columns, coord, coord_name):
    """Return a non-negative radial/axis coordinate for plotting."""
    if "r" in columns:
        return np.abs(columns["r"])
    return coord


def compute_sim_radial_velocity(columns, csv_file):
    if "u" not in columns or "v" not in columns:
        raise ValueError(f"{csv_file.name} must contain u and v columns")

    u = columns["u"]
    v = columns["v"]

    if "x" in columns and "y" in columns:
        x = columns["x"]
        y = columns["y"]
        r_abs = np.sqrt(x*x + y*y)

        ur = np.zeros_like(u)
        nonzero = r_abs > 0.0
        ur[nonzero] = (x[nonzero]*u[nonzero] + y[nonzero]*v[nonzero]) / r_abs[nonzero]
        return ur

    if "_x0" in csv_file.stem:
        return v
    if "_y0" in csv_file.stem:
        return u

    raise ValueError(f"Could not infer radial velocity for {csv_file.name}")


def find_sedov_runs(simulations_dir, resolution):
    pattern = f"sedov_n{resolution}_*"
    runs = sorted([p for p in simulations_dir.glob(pattern) if p.is_dir()])
    if not runs:
        raise FileNotFoundError(
            f"No simulation directories found matching {pattern} in {simulations_dir}"
        )
    return runs


def method_label(run_dir):
    prefix = f"sedov_n{RESOLUTION}_"
    name = run_dir.name

    if name.startswith(prefix):
        key = name[len(prefix):]
    else:
        key = name

    return SIM_LABELS.get(key, key)


def find_slice_files_for_run(run_dir):
    slices_dir = run_dir / "1D_slices"
    if not slices_dir.exists():
        print(f"Skipping {run_dir.name}: no 1D_slices directory")
        return {}

    files = {}
    for csv_file in sorted(slices_dir.glob("*.csv")):
        name = csv_file.stem
        if "diag_y_eq_x" in name:
            files["diag_y_eq_x"] = csv_file
        elif "_x0" in name:
            files["x0"] = csv_file
        elif "_y0" in name:
            files["y0"] = csv_file
    return files


def plot_three_panel_comparison(slice_key, slice_title, run_files, output_dir):
    analytic_r = np.linspace(1.0e-8, RMAX, 2000)
    analytic_rho, analytic_p, analytic_v, shock_r = sedov_profiles(
        analytic_r,
        T_COMPARE,
        gamma=GAMMA,
        omega=OMEGA,
        dim=DIM,
        E0=E_BLAST,
        A=RHO0,
        p_ambient=P_AMBIENT,
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    panels = [
        ("rho", analytic_rho, r"$\rho$", "Density"),
        ("ur", analytic_v, r"$u_r$", "Radial velocity"),
        ("p", analytic_p, r"$p$", "Pressure"),
    ]

    for ax, (quantity, analytic_quantity, ylabel, title) in zip(axes, panels):
        ax.plot(analytic_r, analytic_quantity, color="black", linewidth=1.0, label="analytic Sedov")
        for run_dir, csv_file in run_files:
            columns = load_slice_csv(csv_file)
            coord, coord_name = get_slice_coordinate(columns)
            mask = positive_slice_mask(columns, coord, coord_name)
            plot_coord = positive_plot_coordinate(columns, coord, coord_name)

            if quantity == "ur":
                sim_quantity = compute_sim_radial_velocity(columns, csv_file)
            else:
                if quantity not in columns:
                    print(f"Skipping {quantity} for {csv_file}: column not found")
                    continue
                sim_quantity = columns[quantity]

            order = np.argsort(plot_coord[mask])
            ax.plot(
                plot_coord[mask][order],
                sim_quantity[mask][order],
                "x",
                markersize=2,
                linestyle="none",
                label=method_label(run_dir),
            )

        #ax.set_title(title)
        ax.set_xlabel("r")
        ax.set_ylabel(ylabel)
        ax.set_xlim(RMIN, RMAX)
        ax.grid(True)

    axes[0].legend(fontsize=8)
    #fig.suptitle(
    #    f"Analytic Sedov comparison, {slice_title}, n={RESOLUTION}, "
    #    f"t={T_COMPARE:.3e}, R={shock_r:.3e}"
    #)
    fig.tight_layout()

    output_file = output_dir / f"sedov_n{RESOLUTION}_{slice_key}_positive_rho_ur_p_comparison.png"
    fig.savefig(output_file, dpi=200)
    plt.close(fig)
    print(f"Saved comparison to: {output_file}")


def main():
    if not SIMULATIONS_DIR.exists():
        raise FileNotFoundError(f"Simulations directory does not exist: {SIMULATIONS_DIR}")

    alpha = compute_alpha(GAMMA, OMEGA, DIM)
    print(f"analytic alpha = {alpha:.8f}")

    runs = find_sedov_runs(SIMULATIONS_DIR, RESOLUTION)
    print("Found runs:")
    for run in runs:
        print(f"  {run.name}")

    slice_groups = {"x0": [], "y0": [], "diag_y_eq_x": []}
    for run in runs:
        files = find_slice_files_for_run(run)
        for key in slice_groups:
            if key in files:
                slice_groups[key].append((run, files[key]))
            else:
                print(f"Skipping {run.name} for {key}: CSV not found")

    output_dir = SIMULATIONS_DIR / f"sedov_n{RESOLUTION}_analytic_comparison_plots"
    output_dir.mkdir(exist_ok=True)

    slice_titles = {
        "x0": "x=0, positive y",
        "y0": "y=0, positive x",
        "diag_y_eq_x": "y=x diagonal, positive quadrant",
    }

    for slice_key, run_files in slice_groups.items():
        if run_files:
            plot_three_panel_comparison(slice_key, slice_titles[slice_key], run_files, output_dir)


if __name__ == "__main__":
    main()
