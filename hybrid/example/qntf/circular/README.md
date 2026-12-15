# Circularly polarized wave (quasi-neutral two-fluid model)  

A right-hand polarized (R-mode) wave of finite amplitude propagates along the ambient magnetic field on a periodic domain, solved with the quasi-neutral two-fluid model.  
This is a nonlinear solution of the model, so the wave should propagate without changing its shape; the deviation from the analytic wave measures the numerical dispersion and dissipation.  

The ambient field $B_0 = 1$ is along the wave vector $`\boldsymbol{k}`$, and the transverse field rotates with the amplitude `bp` $= \delta B / B_0$:  

```math
\boldsymbol{B} = B_0 \, \hat{\boldsymbol{e}}_1
  + \delta B \left[ \cos(\boldsymbol{k} \cdot \boldsymbol{x} - \omega t) \, \hat{\boldsymbol{e}}_2
  - \sin(\boldsymbol{k} \cdot \boldsymbol{x} - \omega t) \, \hat{\boldsymbol{e}}_3 \right] ,
```

where $`\hat{\boldsymbol{e}}_1 = \boldsymbol{k} / k`$ and $`\hat{\boldsymbol{e}}_2`$, $`\hat{\boldsymbol{e}}_3`$ are transverse unit vectors.  
The ion and electron velocities are those of the linear wave, which is an exact solution for any amplitude.  
The electric field follows from Ohm's law: the RK3 integrator solves it before the first advance, so the initial electric field of the setup only serves as the starting guess.  
The density is uniform (ion mass density 1, electron `1 / mie`), and the pressure is shared equally by ions and electrons.  
The wave spans the domain once in each direction; `config.toml` has $`\boldsymbol{k} = (1, 2, 0)`$ on a $2\pi \times \pi$ domain.  

Lengths are in units of the ion inertial length and times in units of the inverse ion cyclotron frequency.  
The frequency $\omega$ is the R-mode branch of the two-fluid dispersion relation for the mass ratio `mie` (see below).  

Both ions and electrons are fluids (`Ns = 0`), advanced with the RK3 integrator.  
The electrons are adiabatic, with the constant entropy $`p_e / \rho_e^{\gamma}`$ of the initial state.  

## Running  

Configure the build with `-DPICNIX_BUILD_HYBRID=ON` (the Hybrid module is off by default).  
The example is built in `<build>/example/qntf/circular`, where `config.toml` is copied; run it there:  

```sh
mpiexec -n 4 ./main.out -c config.toml -t 6.65
```

The number of MPI ranks must not exceed the number of chunks (`Cx * Cy = 4` in `config.toml`).  
The field and fluid diagnostics write `data/field/<step>.json` and `data/fluid/<step>.json` every 4 steps.  
The last output is at step 200, after five wave periods; the run then takes one more step, which is not written.  
`hybrid/unittest/config/qntf/circular.toml` is a coarse version used by the CTest suite.  

### Time step and run length  

The time step should divide the wave period $T = 2 \pi / \omega$, so that the outputs fall on whole periods.  
$\omega$ is the positive root of the R-mode dispersion relation, with the wavenumber $k$ in units of the inverse ion inertial length, $\omega$ in units of the ion cyclotron frequency, and the mass ratio $M$ = `mie`:  

```math
(k^2 + M + 1) \, \omega^2 - k^2 (M - 1) \, \omega - k^2 M = 0 .
```

The wave spans the domain once in each direction, so the wavenumber `k0` $= |\boldsymbol{k}|$ sets the domain size, and `Nx`, `Ny` set the resolution and the direction of $`\boldsymbol{k}`$.  
`config.toml` sets `k0` $= \sqrt{5}$ with `Nx = 64` and `Ny = 32`, which gives the $2\pi \times \pi$ domain and $`\boldsymbol{k} = (1, 2, 0)`$.  
Changing `k0` changes the wavelength $2 \pi / k_0$, and changing `mie` changes the frequency; either way the period changes, and `delt` and `-t` must be recomputed by hand.  
Changing `Nx` or `Ny` keeps the period but changes the grid spacing and the direction of $`\boldsymbol{k}`$, so the Courant number must be checked again.  

1. Set `delt` to $T / N$ for an integer $N$ that keeps the Courant number below `cfl_max`. Otherwise the run stops at the first step that exceeds it.  
2. Choose the output `interval` as a divisor of $N$, so that every period ends on an output.  
3. For five periods, pass `-t` strictly between $5 T$ and $5 T$ + `delt`, best midway, e.g. $5 T$ + `delt / 2`. The diagnostics are written before each step while the time is below `-t`, so the last output is at step $5 N$ (the run then takes one more step, which is not written).  

The run length cannot be set in the configuration file.  
Without `-t`, the run continues until the wall-clock limit `-e` (one hour by default).  

The table lists tested sets with `Nx = 64`, `Ny = 32`, `cfl_max = 0.5` and 10 outputs per period; with the listed `-t`, the last output of each is at step $5 N$, after five periods.  
The first row is `config.toml`.  
The error is the relative $`L_2`$ error of the transverse magnetic field against the analytic wave after five periods, as shown by the quicklook script.  

| `k0` | `mie` | $\omega$ | $T$ | $N$ | `delt` | `interval` | `-t` | Courant number | Error |
|---|---|---|---|---|---|---|---|---|---|
| 2.23606797749979 ($\sqrt{5}$) | 25 | 4.7245 | 1.3299 | 40 | 0.03324820682908495 | 4 | 6.65 | 0.28 | 3.0% |
| 2.23606797749979 ($\sqrt{5}$) | 100 | 5.5238 | 1.1375 | 80 | 0.014218553168619596 | 8 | 5.69 | 0.40 | 6.1% |
| 1.118033988749895 ($\sqrt{5} / 2$) | 25 | 1.7545 | 3.5811 | 80 | 0.04476395523758936 | 8 | 17.91 | 0.32 | 3.7% |
| 4.47213595499958 ($2 \sqrt{5}$) | 25 | 11.3892 | 0.5517 | 40 | 0.013792028848962402 | 4 | 2.76 | 0.25 | 3.0% |

With $N = 40$, the second and third sets exceed `cfl_max = 0.5` (Courant numbers 0.81 and 0.64), so they use $N = 80$.  

## Quicklook  

```sh
python <source>/hybrid/example/qntf/circular/quicklook.py data/profile.msgpack
```

The script needs the `picnix` package (`python/`) and reads the data with `picnix.hybrid.Run`.  
It writes `circular-wave-<step>.png` with two panels, both against the wave phase $`\boldsymbol{k} \cdot \boldsymbol{x} / 2 \pi`$ over one wavelength:  

- the transverse magnetic field at the output nearest to the time given by `-t` (default: five wave periods), together with the analytic wave at that time and the relative $`L_2`$ error in the title: $`B_z`$ and the in-plane component $`B_\perp`$ along $`\hat{\boldsymbol{z}} \times \boldsymbol{k}`$;  
- the $t$–$`\boldsymbol{k} \cdot \boldsymbol{x}`$ diagram of $`B_z`$ over the whole run, with dashed lines on the crests of the analytic wave, moving at the phase speed $\omega / k$.  

The wave depends only on the phase, so the script averages the cells with the same phase into one profile point.  
The relative $`L_2`$ error compares $`B_\perp`$ and $`B_z`$ of every cell with the analytic wave,

```math
\epsilon = \left[ \frac{\sum |\boldsymbol{B}_\perp - \boldsymbol{B}_{\perp, \rm exact}|^2}{\sum |\boldsymbol{B}_{\perp, \rm exact}|^2} \right]^{1/2} ,
```

where $`\boldsymbol{B}_\perp = (B_\perp, B_z)`$ and the sums run over the cells; it is about 0.8% after one period and 3% after five periods with `config.toml`.  
`-p` changes the file name prefix.  
The script expects a two-dimensional run (`Nz = 1`).  

## Parameters  

The setup works on one-, two- and three-dimensional grids; `config.toml` and the quicklook script use the $x$–$y$ plane.  
The grid spacing `delh` is derived from `k0` and must not be set.  
The `[parameter]` table takes the following keys; those without a default are required.  

| Key | Default | Description |
|---|---|---|
| `Nx`, `Ny`, `Nz` | `Nx` required, others 1 | Number of cells along $x$, $y$ and $z$; their ratios set the direction of $`\boldsymbol{k}`$. |
| `Cx`, `Cy`, `Cz` | `Cx` required, others 1 | Number of chunks along $x$, $y$ and $z$; `Nx`, `Ny` and `Nz` must be multiples of them. |
| `Ns` | `0` | Number of kinetic species, set by the example; leave it out, or set it to `0`. |
| `scheme` | `rk3` | Time integration scheme; must be `rk3`. |
| `cc` | required | Speed of light. |
| `gamma` | required | Adiabatic index. |
| `delt` | required | Time step; see [Time step and run length](#time-step-and-run-length). |
| `cfl_max` | `1.0` | Largest allowed Courant number. The Courant number is $`\Delta t \, v_{\max} / \Delta h`$, with the fastest signal speed $`v_{\max}`$ of the scheme in any direction (not the phase speed of the wave); the run stops at the first step that exceeds `cfl_max`. |
| `ohm_solver` | `"gs"` | Solver of Ohm's law: `"gs"`, the symmetric Gauss-Seidel iteration (a forward and a backward sweep per iteration), `"cg"`, the preconditioned conjugate gradient method, or `"petsc"`, PETSc (only in a build with `PICNIX_ENABLE_PETSC=ON`, and only for a periodic domain). CG converges much faster when the grid resolves the electron inertial length. |
| `ohm_petsc` | none | Table of PETSc options of the `"petsc"` solver (an error with another solver), without the leading `-`, e.g. `pc_type = "hypre"`. The defaults are `ksp_type = "cg"`, `ksp_norm_type = "unpreconditioned"` and `pc_type = "gamg"`; `ohm_tolerance` and `ohm_max_iterations` set the tolerances. The `PETSC_OPTIONS` environment variable is read as well; the command line is not. |
| `ohm_preconditioner` | `"jacobi"` | Preconditioner of the `"cg"` solver (an error with another solver): `"jacobi"` (diagonal), `"gs"` (symmetric Gauss-Seidel in the red-black ordering; needs an even number of cells along each direction with more than one cell), `"block_gs"` (a forward and a backward Gauss-Seidel sweep within each chunk) or `"none"`. |
| `ohm_max_iterations` | `100` | Iteration limit of the Ohm's law solver. Reaching it prints a warning, and the last iterate is used. |
| `ohm_tolerance` | `1.0e-5` | Relative residual at which the Ohm's law solver stops. |
| `ohm_log` | `false` | Write the residual history of the Ohm's law solver for every step to `<basedir>/ohm/step_<n>.log` (rank 0). |
| `mie` | required | Ion-to-electron mass ratio. |
| `lp` | `1.0` | Ion inertial length at unit ion mass density; leave it at `1`, the unit of length. |
| `k0` | see the description | Magnitude of the wave vector, in units of the inverse ion inertial length. The wave spans the domain once in each direction, which fixes the domain size and the grid spacing `delh`. Without `k0`, the longest direction spans $2\pi$. |
| `bp` | required | Wave amplitude $`\delta B / B_0`$. |
| `beta` | required | Total pressure $`p_i + p_e`$ in units of $`B_0^2`$, shared equally by ions and electrons. The plasma beta, relative to the magnetic pressure $`B_0^2 / 2`$, is `2 * beta`. |

`config.toml` runs the Ohm solver with at most 50 iterations and the tolerance `1e-3`.  

## Validation  

The CTest suite runs `hybrid/unittest/config/qntf/circular.toml` in its decomposition, restart and regression tests.  
See `scripts/integration/hybrid/README.md` for further validation.  
