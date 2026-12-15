# Electromagnetic ion beam instability (hybrid model)  

A dilute, cold ion beam streams along the ambient magnetic field through the core ions, and excites right-hand polarized waves via the cyclotron resonance of the beam ions.  
This is one of the standard test problems for hybrid codes; the setup follows Run-2A of Amano (2018).  

Both ion populations are kinetic, and the electrons are an adiabatic fluid.  
With `core = "fluid"` the core is a charged ion fluid instead, and only the beam is kinetic (see [Fluid core](#fluid-core)).  
The one-dimensional periodic domain along $x$ has the uniform magnetic field $`B_0 = 1`$ along $x$.  
Lengths are in units of the ion inertial length $`c / \omega_{pi}`$, times in units of the inverse ion cyclotron frequency $`\Omega_{ci}^{-1}`$, and velocities in units of the Alfvén speed $`v_A`$.  

The core and the beam have the densities $`1 - n_b`$ and $`n_b`$ and the drifts  

```math
V_c = -n_b \, V_{rel}, \qquad V_b = (1 - n_b) \, V_{rel}
```

along the field, where $`V_{rel}`$ = `vbd` is the relative streaming speed.  
The ion current then vanishes, and the simulation frame is the rest frame of the electrons.  
Each population is a drifting Maxwellian with the plasma beta `betac` (core) or `betab` (beam), $`\beta = 2 n T / B_0^2`$, sampled with a reproducible random sequence per chunk.  

`config.toml` has $`n_b = 0.02`$ and $`V_{rel} = 10`$ ($`V_b = 9.8`$, $`V_c = -0.2`$), and $`\beta_c = 0.98`$ and $`\beta_b = 0.02`$, the same thermal speed $`1 / \sqrt{2}`$ for both populations; the electron beta is $`\beta_e = 1`$.  
The linear theory gives the maximum growth rate $`\gamma \approx 0.20`$ at $`k \approx 0.12`$, with the real frequency $`\omega \approx 0.22`$; the waves propagate along the beam.  
The domain length 256 fits modes 4 to 6 ($k$ = 0.098, 0.123, 0.147) around the maximum.  
The waves grow from the particle noise and saturate at $`t \approx 50`$ with $`\delta B / B_0 \sim 1`$; the beam ions then oscillate in phase with the waves and are pitch-angle scattered.  

## Fluid core  

With `core = "fluid"` the core ions are the ion fluid of the model, with the charge-to-mass ratio of the kinetic ions, and only the beam is kinetic: the generalized hybrid model of Amano (2018), in which a minor kinetic population, such as energetic particles, interacts with a fluid bulk plasma.  
The fluid core has the density $`1 - n_b`$, the drift $`V_c`$ and the isotropic pressure $`\beta_c / 2`$ of the kinetic core, so both runs start from the same plasma; the core is far from the cyclotron resonance, so the linear theory is nearly the same.  
The run log records the charged ion fluid (`"ion_fluid": "charged"`) and one kinetic species.  

To run it, add `core = "fluid"` to the `[parameter]` table of a copy of `config.toml`.  
With half the particles, it takes about half the time.  
The waves grow at the rates of the linear theory, as with the kinetic core, but start later ($`t \approx 63`$ instead of 50) from the lower noise of the core.  
The quicklook script then takes the core energy from the ion fluid.  
The total energy is the sum of the `history.txt` columns, including the energy of the fluid core (`fluid_ion`).  

## Running  

Configure the build with `-DPICNIX_BUILD_HYBRID=ON` (the Hybrid module is off by default).  
The example is built in `<build>/example/hybrid/beam`, where `config.toml` is copied; run it there:  

```sh
mpiexec -n 16 ./main.out -c config.toml -t 100.005
```

The number of MPI ranks must not exceed the number of chunks (`Cx = 16` in `config.toml`).  
The run takes 10000 steps with $`2 \times 512 \times 1024`$ particles, about 5 minutes on 16 cores.  
The field and fluid diagnostics write `data/field/<step>.json` and `data/fluid/<step>.json` every 50 steps ($`\Delta t_{\rm out} = 0.5`$), and the history diagnostic writes the energies every 10 steps.  
The last output is at step 10000, $t = 100$; the run then takes one more step, which is not written.  

`beam.toml`, `beam_np4.toml` and `beam_fluid.toml` (a fluid core) in `hybrid/unittest/config/` are small three-dimensional versions used by the CTest suite, and `beam_rebalance*.toml` there are used by its load-balancing tests.  

## Quicklook  

```sh
python <source>/hybrid/example/hybrid/beam/quicklook.py data/profile.msgpack
```

The script needs the `picnix` package (`python/`) and reads the data with `picnix.hybrid.Run`.  
It writes three figures:  

- `beam-linear.png`: the amplitudes of modes 3 to 7 against time, with the linear growth from `beam-linear-theory.npz` (dashed lines) through the amplitude at $t = 20$;  
- `beam-energy.png`: the parallel and perpendicular kinetic energies of the beam, and the changes of those of the core together with the energy of the transverse magnetic field, normalized to the initial beam energy;  
- `beam-helicity.png`: the $x$–$t$ diagrams of $`B_z`$, and of its parts with positive and negative helicity.  

The mode amplitudes are the Fourier coefficients of $`B_y - i B_z`$, averaged over $y$ and $z$.  
A right-hand mode propagating along $+x$ is $`B_y - i B_z \propto \exp[i (k x - \omega t)]`$, so it appears at the positive wavenumber $k = 2 \pi m / L_x$ of mode $m$, the positive helicity.  
With `config.toml`, modes 3 to 6 grow at the rates of the linear theory up to the saturation at $`t \approx 50`$, and the beam loses parallel energy to the perpendicular motion.  
`-p` changes the file name prefix.  

## Parameters  

The grid may have any dimension; `config.toml` is one-dimensional.  
The `[parameter]` table takes the following keys; those without a default are required.  

| Key | Default | Description |
|---|---|---|
| `Nx`, `Ny`, `Nz` | `Nx` required, others 1 | Number of cells along $x$, $y$ and $z$. |
| `Cx`, `Cy`, `Cz` | `Cx` required, others 1 | Number of chunks along $x$, $y$ and $z$; `Nx`, `Ny` and `Nz` must be multiples of them. |
| `Ns` | `2`, or `1` with a fluid core | Number of kinetic species, set by the example from `core`; leave it out, or set it to the same value. |
| `core` | `"kinetic"` | `"kinetic"` for kinetic core ions, `"fluid"` for a fluid core (generalized hybrid model). |
| `scheme` | `pcc2` | Time integration scheme; must be `pcc2`. |
| `cc` | required | Speed of light. |
| `gamma` | required | Adiabatic index of the electrons. |
| `delt` | required | Time step. |
| `delh` | required | Grid spacing. |
| `cfl_max` | `1.0` | Largest allowed Courant number of the fluid and field update; the run stops at the first step that exceeds it. |
| `ohm_solver` | `"gs"` | Solver of Ohm's law: `"gs"`, the symmetric Gauss-Seidel iteration (a forward and a backward sweep per iteration), `"cg"`, the preconditioned conjugate gradient method, or `"petsc"`, PETSc (only in a build with `PICNIX_ENABLE_PETSC=ON`, and only for a periodic domain). CG converges much faster when the grid resolves the electron inertial length. |
| `ohm_petsc` | none | Table of PETSc options of the `"petsc"` solver (an error with another solver), without the leading `-`, e.g. `pc_type = "hypre"`. The defaults are `ksp_type = "cg"`, `ksp_norm_type = "unpreconditioned"` and `pc_type = "gamg"`; `ohm_tolerance` and `ohm_max_iterations` set the tolerances. The `PETSC_OPTIONS` environment variable is read as well; the command line is not. |
| `ohm_preconditioner` | `"jacobi"` | Preconditioner of the `"cg"` solver (an error with another solver): `"jacobi"` (diagonal), `"gs"` (symmetric Gauss-Seidel in the red-black ordering; needs an even number of cells along each direction with more than one cell), `"block_gs"` (a forward and a backward Gauss-Seidel sweep within each chunk) or `"none"`. |
| `ohm_max_iterations` | `100` | Iteration limit of the Ohm's law solver. Reaching it prints a warning, and the last iterate is used. |
| `ohm_tolerance` | `1.0e-5` | Relative residual at which the Ohm's law solver stops. |
| `ohm_log` | `false` | Write the residual history of the Ohm's law solver for every step to `<basedir>/ohm/step_<n>.log` (rank 0). |
| `Npc` | required | Number of particles per cell of each population. |
| `mie` | required | Ion-to-electron mass ratio. |
| `betae` | required | Electron plasma beta, $`\beta_e = 2 p_e / B_0^2`$. |
| `nb` | required | Beam density $`n_b`$ relative to the electron density; $`0 < n_b < 1`$. |
| `vbd` | required | Relative streaming speed $`V_{rel}`$ of the beam and the core. |
| `betac` | required | Plasma beta of the core, $`\beta_c = 2 n_c T_c / B_0^2`$ with $`n_c = 1 - n_b`$. |
| `betab` | required | Plasma beta of the beam, $`\beta_b = 2 n_b T_b / B_0^2`$. |

The `[application.option]` key `random_seed` (default `42`) seeds the particle sampling.  

The time step $`\Delta t = 0.01`$ resolves the ion cyclotron motion, and a beam ion moves about 0.4 cells per step.  

## Linear theory  

`beam-linear-theory.npz` holds the right-hand mode propagating along the magnetic field for the parameters of `config.toml`: the wavenumber `k`, the real frequency `wre` and the growth rate `wim`.  
It is the solution of the dispersion relation of drifting Maxwellian ions with a cold electron fluid of mass `1 / mie` and without the displacement current,  

```math
k^2 = \sum_{s = c, b} n_s \, \zeta_s^{0} \, Z(\zeta_s^{+})
  - \frac{m_{ie} \, \omega}{\omega - m_{ie}} ,
\qquad
\zeta_s^{0} = \frac{\omega - k V_s}{k w_s} , \quad
\zeta_s^{+} = \frac{\omega - k V_s + 1}{k w_s} ,
```

where $Z$ is the plasma dispersion function, $`w_s = \sqrt{2 T_s / m}`$, and $`m_{ie}`$ = `mie`.  
Other parameters need a new table from a linear dispersion solver.  

## Validation  

The CTest suite runs `hybrid/unittest/config/hybrid/beam.toml` and `beam_np4.toml` in its regression, restart, decomposition and load-balancing tests, and `beam_fluid.toml` (a fluid core) in its regression, restart and decomposition tests.  
See `scripts/integration/hybrid/README.md` for further validation.  

## Reference  

T. Amano, A generalized quasi-neutral fluid-particle hybrid plasma model and its application to energetic-particle-magnetohydrodynamics hybrid simulation, J. Comput. Phys. 366, 366 (2018).  
