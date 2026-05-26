import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from hydro.initial_conditions import initialize_kelvin_helmholtz
from hydro.time_integration import rk4_step, timestep
from hydro.diagnostics import print_primitive_minmax
from hydro.plotting import save_solution_frame, save_1d_slices
from hydro.make_movie import make_movies_for_simulation

def main():
    gamma = 1.4
    cfl = 0.20

    nx = 512 #128 256 512 1024
    ny = 512 #128 256 512 1024

    # Choices: "minmod" or "weno5".
    reconstruction_method = "weno5"

    # Choices: "hll" or "hllc".
    flux_solver = "hllc"

    ng = 3 if reconstruction_method == "weno5" else 2

    xmin, xmax = -0.5, 0.5
    ymin, ymax = -0.5, 0.5

    t = 0.0
    tmax = 5.0
    save_every = 8
    
    prefix = "KH"
    
    # Path to repo root:
    repo_dir = Path(__file__).resolve().parents[1]
    
    # Create simulations directory if it does not exist:
    simulations_dir = repo_dir / "simulations"
    simulations_dir.mkdir(exist_ok=True)
    
    # Build simulation output directory name:
    if nx == ny:
        sim_name = f"{prefix}_n{nx}_{reconstruction_method}_{flux_solver}"
    else:
        sim_name = f"{prefix}_n{nx}x{ny}_{reconstruction_method}_{flux_solver}"
    
    output_dir = simulations_dir / sim_name
    
    
    print(f"Using reconstruction_method = {reconstruction_method}")
    print(f"Using flux_solver = {flux_solver}")
    print(f"Using ng = {ng}")
    print("Initial condition = kelvin_helmholtz")   
    print(f"Output directory = {output_dir}")

    # Plotting options.
    density_cmap = "inferno"
    pressure_cmap = "turbo"
    u_cmap = "RdBu_r"
    v_cmap = "PuOr_r"
    vorticity_cmap = "RdYlBu_r"

    density_vmin = 0.75
    density_vmax = 2.1
    pressure_vmin = 1.35
    pressure_vmax = 2.85
    u_vmin = -1.0
    u_vmax = 1.0
    v_vmin = -1.0
    v_vmax = 1.0
    vorticity_vmin = -75.0
    vorticity_vmax = 75.0
    
    movie_fps = 30

    U, x, y, dx, dy = initialize_kelvin_helmholtz(
        nx, ny, ng, xmin, xmax, ymin, ymax, gamma
    )

    plot_kwargs = dict(
        density_cmap=density_cmap,
        pressure_cmap=pressure_cmap,
        u_cmap=u_cmap,
        v_cmap=v_cmap,
        vorticity_cmap=vorticity_cmap,
        density_vmin=density_vmin,
        density_vmax=density_vmax,
        pressure_vmin=pressure_vmin,
        pressure_vmax=pressure_vmax,
        u_vmin=u_vmin,
        u_vmax=u_vmax,
        v_vmin=v_vmin,
        v_vmax=v_vmax,
        vorticity_vmin=vorticity_vmin,
        vorticity_vmax=vorticity_vmax,
    )

    step = 0
    save_solution_frame(U, gamma, ng, xmin, xmax, ymin, ymax,
                        step, t, output_dir, **plot_kwargs)
    print_primitive_minmax(U, gamma, ng, step, t)

    while t < tmax:
        dt = timestep(U, dx, dy, gamma, cfl, ng)
        if t + dt > tmax:
            dt = tmax - t

        U = rk4_step(U, dt, dx, dy, gamma, ng, reconstruction_method, flux_solver)
        t += dt
        step += 1

        print_primitive_minmax(U, gamma, ng, step, t)

        if step % save_every == 0:
            save_solution_frame(U, gamma, ng, xmin, xmax, ymin, ymax,
                                step, t, output_dir, **plot_kwargs)

    save_1d_slices(
        U, gamma, ng, x, y, output_dir,
        basename=f"slices_t{t:.5e}_step{step:05d}",
    )

    save_solution_frame(U, gamma, ng, xmin, xmax, ymin, ymax,
                        step, t, output_dir, **plot_kwargs)
    
    make_movies_for_simulation(output_dir, fps=movie_fps)


if __name__ == "__main__":
    main()
