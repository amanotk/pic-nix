# Circularly polarized wave (quasi-neutral two-fluid model)  

This example is the port of the legacy Hybrid3D `fluid/circular` problem.  
A right-hand polarized wave propagates along the wave vector $`\boldsymbol{k} = (1, 2, 0)`$ on a $2\pi \times \pi$ periodic domain, with the ambient magnetic field along $`\boldsymbol{k}`$.  
The wave frequency is the R-mode branch of the two-fluid dispersion relation for the mass ratio `mie`.  

Both ions and electrons are fluids (`Ns = 0`), so the application uses the RK3 integrator.  
The electrons are adiabatic, with the constant entropy $`p_e / \rho_e^{\gamma}`$ of the initial state.  

## Running  

```sh
mpiexec -n 4 ./main.out -c config.toml -t 6.65
```

Five wave periods take 200 steps.  
The field and fluid diagnostics write `data/field/<step>.json` and `data/fluid/<step>.json` every 4 steps.  
`config_test.toml` is a coarse version used by the CTest suite.  

## Parameters  

The `[parameter]` table takes the common Hybrid keys (`Nx`, `Ny`, `Nz`, `Cx`, `Cy`, `Cz`, `Ns`, `cc`, `gamma`, `delt`, `delh`, `mie`, and the ion inertial length `lp`, default `1.0`) and the following:  

| Key | Default | Description |
|---|---|---|
| `integrator` | `pcc2` if `Ns > 0`, else `rk3` | Time integrator. `pcc2` requires kinetic species, `rk3` requires none. |
| `cfl` | `1.0` | Largest allowed Courant number $`\Delta t \, v_{max} / \min(\Delta x, \Delta y, \Delta z)`$. The run stops if a step exceeds it. |
| `ohm_max_iterations` | `100` | Iteration limit of the SSOR2 Ohm's law solver. Reaching it prints a warning, and the last iterate is used. |
| `ohm_tolerance` | `1.0e-5` | Relative residual at which the SSOR2 solver stops. |
| `ohm_log` | `false` | Write the SSOR2 residual history of every step to `<basedir>/ssor/step_<n>.log` (rank 0). |
| `bp` | | Wave amplitude $`\delta B / B_0`$. |
| `beta` | | Total plasma beta, shared equally by ions and electrons. |

The time step is fixed.  
The legacy code chose it adaptively by powers of two from `cfl`; `config.toml` sets the value it selected, together with the legacy `cfl = 0.5` and the legacy Ohm solver settings (50 iterations, tolerance `1e-3`).  

## Comparison with the legacy code  

`scripts/integration/hybrid/fluid_compare.py` compares the output with a legacy `circular.h5`; see `scripts/integration/hybrid/README.md`.  
The port drops the Laplacian term of the SSOR2 Ohm solver along $z$, which has no extent, while the legacy code keeps it.  
This changes the convergence rate of the solver but not its solution, so the two codes agree to the solver tolerance: about $10^{-3}$ with the settings of `config.toml`.  
With one chunk (`Cx = Cy = 1`) and a tight Ohm tolerance in both codes (`ohm_tolerance = 1e-10`), the port reproduces the legacy run to $5 \times 10^{-10}$ relative over five periods.  
With several chunks the SSOR2 sweeps run per chunk, so the solution differs from a single-domain run within the solver tolerance.  
