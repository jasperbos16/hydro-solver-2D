# Hydro Solver 2D

A Python finite-volume solver for the two-dimensional compressible Euler equations on a uniform Cartesian grid. The solver evolves mass, momentum in both directions, and total energy using an ideal-gas equation of state. It includes a Sedov blast wave and a Kelvin–Helmholtz instability as example problems.

## Numerical methods

- **Reconstruction** — piecewise-linear reconstruction with a minmod limiter (`minmod`) or fifth-order weighted essentially non-oscillatory reconstruction (`weno5`).
- **Interface fluxes** — HLL or HLLC approximate Riemann solvers (`hll` or `hllc`).
- **Time integration** — fourth-order Runge–Kutta with an adaptive time step based on the CFL condition and the maximum signal speed in each direction.
- **Boundary conditions** — periodic ghost-cell boundaries along both axes.

The solver uses Numba-compiled kernels when Numba is installed and otherwise uses its Python/NumPy implementation.

## Installation

From the repository root, create a Python environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib scipy numba
```

NumPy and Matplotlib are used by both simulations. SciPy is used for the analytic Sedov comparison. Numba is optional and recommended for larger runs.

The run scripts call FFmpeg at the end to encode MP4 movies. In [`hydro/make_movie.py`](hydro/make_movie.py), the executable defaults to `/opt/homebrew/bin/ffmpeg`. If FFmpeg is installed elsewhere, change that path or use `"ffmpeg"` if the executable is on your `PATH`. To generate only the plots and CSV slices, remove or comment out the final `make_movies_for_simulation(...)` call in the script you run.

## Run a simulation

Edit the settings near the top of `main()` in the relevant script. Set `nx` and `ny` to `64` for a small first run. You can also change the reconstruction method, flux solver, final time (`tmax`), and the number of steps between saved frames (`save_every`).

| Example | Command | What it shows |
| --- | --- | --- |
| Sedov blast wave | `python scripts/run_sedov_blast.py` | A localized energy deposit drives an outward-moving shock. |
| Kelvin–Helmholtz instability | `python scripts/run_kelvin_helmholtz.py` | A perturbed shear layer rolls up into vortices. |

Each simulation writes to a folder named for the problem, grid size, reconstruction method, and flux solver. For example, a 64 × 64 Sedov run with WENO5 and HLLC produces:

```text
simulations/sedov_n64_weno5_hllc/
├── 2D_gridfunctions/   # PNG frames for density, pressure, u, v, and vorticity
├── 1D_slices/          # Final x=0, y=0, and y=x slices as CSV files
└── movies/             # One MP4 per plotted field when FFmpeg is enabled
```

Here, `u` and `v` are the velocity components along the x- and y-axes. Runs with the same problem, grid size, reconstruction, and flux solver reuse the same directory. Move or rename an earlier run if you want to keep its outputs separate.

## Compare the Sedov result with the analytic solution

1. Run the Sedov example on a square grid. To compare numerical methods, repeat at the same resolution and final time with different reconstruction or flux settings.
2. In [`scripts/sedov_analytic_compare.py`](scripts/sedov_analytic_compare.py), set `REPO_DIR = Path(__file__).resolve().parents[1]` to locate the repository automatically. Set `RESOLUTION` and `T_COMPARE` to match the run, and keep the analytic problem parameters consistent with the simulation setup.
3. Run `python scripts/sedov_analytic_compare.py`.

The script finds matching Sedov runs and plots density, pressure, and radial velocity from their final slices against the two-dimensional self-similar blast-wave solution. It saves the figures under `simulations/sedov_n<resolution>_analytic_comparison_plots/`.

## Code layout

- [`hydro/`](hydro/) contains the solver, initial conditions, diagnostics, plotting, and movie generation.
- [`scripts/`](scripts/) contains the two simulation drivers and the analytic comparison.
