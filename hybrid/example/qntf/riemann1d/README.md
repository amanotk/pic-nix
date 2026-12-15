# One-dimensional Riemann problem (quasi-neutral two-fluid model)  

The Brio–Wu shock tube (Brio & Wu 1988) along $x$ on the unit interval, solved with the quasi-neutral two-fluid model.  
Two uniform states at rest are separated at $x = 0.5$:  

| | $\rho$ | $p$ | $`B_x`$ | $`B_y`$ |
|---|---|---|---|---|
| left, $x < 0.5$ | 1 | 1 | 0.75 | 1 |
| right, $x > 0.5$ | 0.125 | 0.1 | 0.75 | −1 |

The adiabatic index is $\gamma = 2$, and the magnetic field is in rationalized units, so the magnetic pressure is $B^2 / 2$.  
The ion inertial length (`lp` $= 10^{-4}$ at unit density) is much smaller than the grid spacing, so the solution approaches that of ideal MHD: from left to right, a fast rarefaction, a compound wave, a contact discontinuity, a slow shock and a fast rarefaction.  

Both ions and electrons are fluids (`Ns = 0`), advanced with the RK3 integrator.  
The density is split between the species by mass, with ion mass 1 and electron mass `1 / mie`.  
The electrons are cold, so the ions carry the whole pressure.  

The $x$ boundaries use a mirror stencil: the ghost cells copy the interior cells without sign changes, and the normal magnetic field is reflected about the boundary face.  
This is not a reflecting wall, because the normal velocity is not reversed.  
The example makes the chunk map non-periodic along $x$ and overrides `HybridChunk::set_boundary_halo()` with `HybridChunk::set_mirror_boundary()`.  
By the ideal-MHD fast speeds of the two states, the fast rarefactions reach the right boundary at $t \approx 0.14$ and the left one at $t \approx 0.28$; compare with Brio & Wu at $t = 0.1$.  

## Running  

Configure the build with `-DPICNIX_BUILD_HYBRID=ON` (the Hybrid module is off by default).  
The example is built in `<build>/example/qntf/riemann1d`, where `config.toml` is copied; run it there:  

```sh
mpiexec -n 4 ./main.out -c config.toml -t 0.5001
```

The number of MPI ranks must not exceed the number of chunks (`Cx = 4` in `config.toml`).  
The field and fluid diagnostics write `data/field/<step>.json` and `data/fluid/<step>.json` every 64 steps ($`\Delta t_{\rm out} = 0.01`$).  
The last output is at step 3200, $t = 0.5$; the run then takes one more step, which is not written.  
`hybrid/unittest/config/qntf/riemann1d.toml` is a coarse version used by the CTest suite.  

## Quicklook  

```sh
python <source>/hybrid/example/qntf/riemann1d/quicklook.py -t 0.1 data/profile.msgpack
```

The script needs the `picnix` package (`python/`) and reads the data with `picnix.hybrid.Run`.  
For the field and fluid output nearest to the given time (default $t = 0.1$), it writes two figures, with the initial condition as grey dashed lines:  

- `riemann1d-mhd-<step>.png`: ion density, ion pressure, ion velocities $`v_x`$ and $`v_y`$, and $`B_y`$;  
- `riemann1d-velocity-<step>.png`: electron and ion velocities $`v_x`$, $`v_y`$ and $`v_z`$.  

`-p` changes the file name prefix.  

## Parameters  

The grid must be one-dimensional.  
The domain is the unit length, so the grid spacing is `delh = 1 / Nx`; it is derived, and the configuration must not set it.  
The `[parameter]` table takes the following keys; those without a default are required.  

| Key | Default | Description |
|---|---|---|
| `Nx` | required | Number of cells along $x$. |
| `Ny`, `Nz` | 1 | Must be `1`. |
| `Cx` | required | Number of chunks along $x$; `Nx` must be a multiple of it. |
| `Cy`, `Cz` | 1 | Must be `1`. |
| `Ns` | `0` | Number of kinetic species, set by the example; leave it out, or set it to `0`. |
| `scheme` | `rk3` | Time integration scheme; must be `rk3`. |
| `cc` | required | Speed of light. |
| `gamma` | required | Adiabatic index. |
| `delt` | required | Time step. |
| `cfl_max` | `1.0` | Largest allowed Courant number. The Courant number is $`\Delta t \, v_{\max} / \Delta h`$, with the fastest signal speed $`v_{\max}`$ of the scheme in any direction; the run stops at the first step that exceeds `cfl_max`. |
| `ohm_solver` | `"gs"` | Solver of Ohm's law: `"gs"`, the symmetric Gauss-Seidel iteration (a forward and a backward sweep per iteration), `"cg"`, the preconditioned conjugate gradient method, or `"petsc"`, PETSc (only in a build with `PICNIX_ENABLE_PETSC=ON`, and only for a periodic domain). CG converges much faster when the grid resolves the electron inertial length. |
| `ohm_petsc` | none | Table of PETSc options of the `"petsc"` solver (an error with another solver), without the leading `-`, e.g. `pc_type = "hypre"`. The defaults are `ksp_type = "cg"`, `ksp_norm_type = "unpreconditioned"` and `pc_type = "gamg"`; `ohm_tolerance` and `ohm_max_iterations` set the tolerances. The `PETSC_OPTIONS` environment variable is read as well; the command line is not. |
| `ohm_preconditioner` | `"jacobi"` | Preconditioner of the `"cg"` solver (an error with another solver): `"jacobi"` (diagonal), `"gs"` (symmetric Gauss-Seidel in the red-black ordering; needs an even number of cells along each direction with more than one cell), `"block_gs"` (a forward and a backward Gauss-Seidel sweep within each chunk) or `"none"`. |
| `ohm_max_iterations` | `100` | Iteration limit of the Ohm's law solver. Reaching it prints a warning, and the last iterate is used. |
| `ohm_tolerance` | `1.0e-5` | Relative residual at which the Ohm's law solver stops. |
| `ohm_log` | `false` | Write the residual history of the Ohm's law solver for every step to `<basedir>/ohm/step_<n>.log` (rank 0). |
| `mie` | required | Ion-to-electron mass ratio. |
| `lp` | `1.0` | Ion inertial length at unit ion mass density. It scales the charge-to-mass ratios, $`q/m \propto c / l_p`$. |
| `bn` | required | Normal magnetic field $`B_x`$. |
| `n_l`, `n_r` | required | Mass density $\rho$ of the left and right states. |
| `un_l`, `un_r` | required | Normal velocity $`v_x`$. |
| `ut_l`, `ut_r` | required | Transverse velocity $`v_y`$. |
| `p_l`, `p_r` | required | Pressure (carried by the ions). |
| `bt_l`, `bt_r` | required | Transverse magnetic field $`B_y`$. |

The time step is fixed.  
`config.toml` uses 1/64 of the output interval, $`\Delta t = 1.5625 \times 10^{-4}`$; the Courant number is 0.24 at the start, and the run to $t = 0.5$ stays below `cfl_max = 0.5`.  
The Ohm solver runs with at most 50 iterations and the tolerance `1e-3`.  

## Validation  

The CTest suite runs `hybrid/unittest/config/qntf/riemann1d.toml` in its decomposition, restart and regression tests.  
See `scripts/integration/hybrid/README.md` for further validation.  

## Reference  

M. Brio and C. C. Wu, An upwind differencing scheme for the equations of ideal magnetohydrodynamics, J. Comput. Phys. 75, 400 (1988).  
