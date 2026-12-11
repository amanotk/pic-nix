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

### Time step and run length  

The time step should divide the wave period $T = 2 \pi / \omega$, so that the outputs fall on whole periods.  
$\omega$ is the positive root of the R-mode dispersion relation, with the wavenumber $k$ in units of the ion inertial length and the mass ratio $M$ = `mie`:  

```math
(k^2 + M + 1) \, \omega^2 - k^2 (M - 1) \, \omega - k^2 M = 0 .
```

The wave spans the domain once in each direction, so the wavenumber `k0` $= |\boldsymbol{k}|$ sets the domain size, and `Nx`, `Ny` set the resolution and the direction of $`\boldsymbol{k}`$.  
`config.toml` sets `k0` $= \sqrt{5}$ with `Nx = 64` and `Ny = 32`, which gives the $2\pi \times \pi$ domain and $`\boldsymbol{k} = (1, 2, 0)`$.  
Changing `k0` or the ratio of `Nx` to `Ny` changes the wavelength, and changing `mie` changes the frequency; either way `delt` and `-t` must be recomputed by hand:  

1. Set `delt` to $T / N$ for an integer $N$ that keeps the Courant number below `cfl_max`. The run stops at the first step if it does not.  
2. Choose the output `interval` as a divisor of $N$, so that every period ends on an output.  
3. Pass a run length between $5 T$ and $5 T$ + `delt` with `-t` for five periods. The diagnostics are written before each step while the time is below `-t`, so the last output is at step $5 N$ (the run then takes one more step, which is not written).  

The run length cannot be set in the configuration file.  
Without `-t`, the run continues until the wall-clock limit `-e` (one hour by default).  

The table lists tested sets with `Nx = 64`, `Ny = 32`, `cfl_max = 0.5` and 10 outputs per period; with the listed `-t`, the last output of each is at step $5 N$, after five periods.  
The first row is `config.toml`.  
The error is the relative $L_2$ error of the transverse magnetic field against the analytic wave after five periods, as shown by the quicklook script.  

| `k0` | `mie` | $\omega$ | $T$ | $N$ | `delt` | `interval` | `-t` | Courant number | Error |
|---|---|---|---|---|---|---|---|---|---|
| 2.23606797749979 ($\sqrt{5}$) | 25 | 4.7245 | 1.3299 | 40 | 0.03324820682908495 | 4 | 6.65 | 0.28 | 3.0% |
| 2.23606797749979 ($\sqrt{5}$) | 100 | 5.5238 | 1.1375 | 80 | 0.014218553168619596 | 8 | 5.69 | 0.40 | 6.1% |
| 1.118033988749895 ($\sqrt{5} / 2$) | 25 | 1.7545 | 3.5811 | 80 | 0.04476395523758936 | 8 | 17.91 | 0.32 | 3.7% |
| 4.47213595499958 ($2 \sqrt{5}$) | 25 | 11.3892 | 0.5517 | 40 | 0.013792028848962402 | 4 | 2.76 | 0.25 | 3.0% |

With $N = 40$, the second and third sets exceed `cfl_max = 0.5` (Courant numbers 0.81 and 0.64), so they use $N = 80$.  

## Quicklook  

```sh
python quicklook.py data/profile.msgpack
```

The script writes `circular-wave-<step>.png` with two panels, both against the wave phase $`\boldsymbol{k} \cdot \boldsymbol{x} / 2 \pi`$ over one wavelength:  

- the transverse magnetic field at the output nearest to the time given by `-t` (default: five wave periods), together with the analytic wave at that time and the relative $L_2$ error in the title: $`B_z`$ and the in-plane component $`B_\perp`$ along $`\hat{\boldsymbol{z}} \times \boldsymbol{k}`$;  
- the $t$–$`\boldsymbol{k} \cdot \boldsymbol{x}`$ diagram of $`B_z`$ over the whole run, with dashed lines on the crests of the analytic wave, moving at the phase speed $\omega / k$.  

The wave depends only on the phase, so the script averages the cells with the same phase into one profile point.  
The relative $L_2$ error compares $`B_\perp`$ and $`B_z`$ of every cell with the analytic wave,

```math
\epsilon = \left[ \frac{\sum |\boldsymbol{B}_\perp - \boldsymbol{B}_{\perp, \rm exact}|^2}{\sum |\boldsymbol{B}_{\perp, \rm exact}|^2} \right]^{1/2} ,
```

where $`\boldsymbol{B}_\perp = (B_\perp, B_z)`$ and the sums run over the cells; it is about 0.8% after one period and 3% after five periods with `config.toml`.  
`-p` changes the file name prefix.  
The data are read with `picnix.hybrid.Run`.  

## Parameters  

The `[parameter]` table takes the common Hybrid keys (`Nx`, `Ny`, `Nz`, `Cx`, `Cy`, `Cz`, `Ns`, `cc`, `gamma`, `delt`, `mie`, and the ion inertial length `lp`, default `1.0`) and the following; the grid spacing `delh` is derived from `k0` and must not be set:  

| Key | Default | Description |
|---|---|---|
| `k0` | see the description | Magnitude of the wave vector, in units of the ion inertial length. The wave spans the domain once in each direction, which fixes the domain size and the grid spacing `delh`. Without `k0`, the longest direction spans $2\pi$. |
| `integrator` | `pcc2` if `Ns > 0`, else `rk3` | Time integrator. `pcc2` requires kinetic species, `rk3` requires none. |
| `cfl_max` | `1.0` | Largest allowed Courant number $`\Delta t \, v_{max} / \min(\Delta x, \Delta y, \Delta z)`$. The run stops if a step exceeds it. |
| `ohm_max_iterations` | `100` | Iteration limit of the SSOR2 Ohm's law solver. Reaching it prints a warning, and the last iterate is used. |
| `ohm_tolerance` | `1.0e-5` | Relative residual at which the SSOR2 solver stops. |
| `ohm_log` | `false` | Write the SSOR2 residual history of every step to `<basedir>/ssor/step_<n>.log` (rank 0). |
| `bp` | | Wave amplitude $`\delta B / B_0`$. |
| `beta` | | Total plasma beta, shared equally by ions and electrons. |

The time step is fixed.  
The legacy code chose it adaptively by powers of two from `cfl`; `config.toml` sets the value it selected, together with `cfl_max = 0.5` (the legacy `cfl`) and the legacy Ohm solver settings (50 iterations, tolerance `1e-3`).  

## Comparison with the legacy code  

`scripts/integration/hybrid/fluid_compare.py` compares the output with a legacy `circular.h5`; see `scripts/integration/hybrid/README.md`.  
The port drops the Laplacian term of the SSOR2 Ohm solver along $z$, which has no extent, while the legacy code keeps it.  
This changes the convergence rate of the solver but not its solution, so the two codes agree to the solver tolerance: about $10^{-3}$ with the settings of `config.toml`.  
With one chunk (`Cx = Cy = 1`) and a tight Ohm tolerance in both codes (`ohm_tolerance = 1e-10`), the port reproduces the legacy run to $5 \times 10^{-10}$ relative over five periods.  
With several chunks the SSOR2 sweeps run per chunk, so the solution differs from a single-domain run within the solver tolerance.  
