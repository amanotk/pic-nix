# Orszag–Tang vortex (quasi-neutral two-fluid model)  

The Orszag–Tang vortex (Orszag & Tang 1979) on the doubly periodic unit square in the $x$–$y$ plane, solved with the quasi-neutral two-fluid model.  
The initial state has the uniform density $\rho = \gamma^2$ and pressure $p = \gamma$, and  

```math
\boldsymbol{v} = (-\sin 2 \pi y, \sin 2 \pi x, 0), \qquad
\boldsymbol{B} = (-\sin 2 \pi y, \sin 4 \pi x, 0),
```

with $\gamma = 5/3$ and the magnetic field in rationalized units.  
The initial electric field is the ideal-MHD one, $`\boldsymbol{E} = -\boldsymbol{v} \times \boldsymbol{B} / c`$; the RK3 integrator replaces it with the solution of Ohm's law before the first advance.  
The vortex steepens into interacting shocks by $t \approx 0.5$.  
The ion inertial length is about 0.05 at the initial density, so the Hall term modifies the small scales, unlike the ideal MHD version of the problem; in particular, it generates $`B_z`$, which stays zero in ideal MHD.  

Both ions and electrons are fluids (`Ns = 0`), advanced with the RK3 integrator.  
The density is split between the species by mass, with ion mass 1 and electron mass `1 / mie`, and the pressure is shared equally.  
The electrons are adiabatic, with the constant entropy $`p_e / \rho_e^{\gamma}`$ of the initial state.  

## Running  

Configure the build with `-DPICNIX_BUILD_HYBRID=ON` (the Hybrid module is off by default).  
The example is built in `<build>/example/qntf/vortex`, where `config.toml` is copied; run it there:  

```sh
mpiexec -n 4 ./main.out -c config.toml -t 1.0001
```

The number of MPI ranks must not exceed the number of chunks (`Cx * Cy = 16` in `config.toml`).  
The field and fluid diagnostics write `data/field/<step>.json` and `data/fluid/<step>.json` every 64 steps ($`\Delta t_{\rm out} = 0.02`$).  
The last output is at step 3200, $t = 1$; the run then takes one more step, which is not written.  
`hybrid/unittest/config/qntf/vortex.toml` is a coarse version used by the CTest suite.  

## Quicklook  

```sh
python <source>/hybrid/example/qntf/vortex/quicklook.py -t 0.5 data/profile.msgpack
```

The script needs the `picnix` package (`python/`) and reads the data with `picnix.hybrid.Run`.  
For the field and fluid output nearest to the given time (default $t = 0.5$), it writes `vortex-snapshot-<step>.png` with three maps in the $x$–$y$ plane:  

- the mass density $`\rho = \rho_i + \rho_e`$;  
- the total temperature $`T = (p_i + p_e) / n`$, with the number density $`n = \rho_i / m_i`$ and $`m_i = 1`$;  
- $`B_z`$, with the in-plane magnetic field lines (contours of the vector potential $`A_z`$, computed for the periodic domain by `picnix.field.get_vector_potential2d`) as black lines.  

`-p` changes the file name prefix.  

## Parameters  

The grid must lie in the $x$–$y$ plane, and one period of the vortex spans the domain in each direction.  
The domain is the unit length along its longest direction, so the grid spacing is `delh = 1 / max(Nx, Ny)`; it is derived, and the configuration must not set it.  
Use `Nx = Ny` for the standard unit square; on a rectangle, the sines above take $x / L_x$ and $y / L_y$.  
The `[parameter]` table takes the following keys; those without a default are required.  

| Key | Default | Description |
|---|---|---|
| `Nx`, `Ny` | required | Number of cells along $x$ and $y$. |
| `Nz` | 1 | Must be `1`. |
| `Cx`, `Cy` | required | Number of chunks along $x$ and $y$; `Nx` and `Ny` must be multiples of them. |
| `Cz` | 1 | Must be `1`. |
| `Ns` | `0` | Number of kinetic species, set by the example; leave it out, or set it to `0`. |
| `scheme` | `rk3` | Time integration scheme; must be `rk3`. |
| `cc` | required | Speed of light. |
| `gamma` | required | Adiabatic index; it also sets the initial density $\gamma^2$ and pressure $\gamma$. |
| `delt` | required | Time step. |
| `cfl_max` | `1.0` | Largest allowed Courant number. The Courant number is $`\Delta t \, v_{\max} / \Delta h`$, with the fastest signal speed $`v_{\max}`$ of the scheme in any direction; the run stops at the first step that exceeds `cfl_max`. |
| `ohm_solver` | `"gs"` | Solver of Ohm's law: `"gs"`, the symmetric Gauss-Seidel iteration (a forward and a backward sweep per iteration), `"cg"`, the preconditioned conjugate gradient method, or `"petsc"`, PETSc (only in a build with `PICNIX_ENABLE_PETSC=ON`, and only for a periodic domain). CG converges much faster when the grid resolves the electron inertial length. |
| `ohm_petsc` | none | Table of PETSc options of the `"petsc"` solver (an error with another solver), without the leading `-`, e.g. `pc_type = "hypre"`. The defaults are `ksp_type = "cg"`, `ksp_norm_type = "unpreconditioned"` and `pc_type = "gamg"`; `ohm_tolerance` and `ohm_max_iterations` set the tolerances. The `PETSC_OPTIONS` environment variable is read as well; the command line is not. |
| `ohm_preconditioner` | `"jacobi"` | Preconditioner of the `"cg"` solver (an error with another solver): `"jacobi"` (diagonal), `"gs"` (symmetric Gauss-Seidel in the red-black ordering; needs an even number of cells along each direction with more than one cell), `"block_gs"` (a forward and a backward Gauss-Seidel sweep within each chunk) or `"none"`. |
| `ohm_max_iterations` | `100` | Iteration limit of the Ohm's law solver. Reaching it prints a warning, and the last iterate is used. |
| `ohm_tolerance` | `1.0e-5` | Relative residual at which the Ohm's law solver stops. |
| `ohm_log` | `false` | Write the residual history of the Ohm's law solver for every step to `<basedir>/ohm/step_<n>.log` (rank 0). |
| `mie` | required | Ion-to-electron mass ratio. |
| `di` | `1.0` | Ion inertial length at unit ion mass density. It scales the charge-to-mass ratios, $`q/m \propto c / d_i`$. |

The ion inertial length at the ion mass density $`\rho_i`$ is $`d_i / \sqrt{\rho_i}`$.  
`config.toml` sets `di` $= 0.05 \, \gamma$; with $`\rho_i = \gamma^2 / (1 + 1 / m_{ie})`$, the initial ion inertial length is $`0.05 \sqrt{1 + 1 / m_{ie}} \approx 0.05`$.  

The time step is fixed.  
`config.toml` uses 1/64 of the output interval, $`\Delta t = 3.125 \times 10^{-4}`$.  
The Courant number is 0.12 at the start; it grows as the shocks form, and the run to $t = 1$ stays below `cfl_max = 0.5`.  
The Ohm solver runs with at most 50 iterations and the tolerance `1e-3`.  

## Validation  

The CTest suite runs `hybrid/unittest/config/qntf/vortex.toml` in its decomposition, restart and regression tests.  
See `scripts/integration/hybrid/README.md` for further validation.  

## Reference  

S. A. Orszag and C.-M. Tang, Small-scale structure of two-dimensional magnetohydrodynamic turbulence, J. Fluid Mech. 90, 129 (1979).  
