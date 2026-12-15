# Parallel ion firehose instability (hybrid model)  

Ions with a parallel temperature much larger than the perpendicular one, at a high parallel beta, excite right-hand polarized waves along the ambient magnetic field: the parallel firehose instability.  
The waves scatter the ions in pitch angle and reduce the temperature anisotropy.  
The setup follows case 2 of Seough et al. (2015).  

The ions are kinetic, and the electrons are an adiabatic fluid.  
The one-dimensional periodic domain along $x$ has the uniform magnetic field $`B_0 = 1`$ along $x$.  
Lengths are in units of the ion inertial length $`c / \omega_{pi}`$, times in units of the inverse ion cyclotron frequency $`\Omega_{ci}^{-1}`$, and velocities in units of the Alfvén speed $`v_A`$.  

The ions are a bi-Maxwellian at rest with unit density, given by their plasma betas `betai_para` along and `betai_perp` across the magnetic field:  

```math
\beta_{\parallel} = \frac{2 n T_{\parallel}}{B_0^2}, \qquad
\beta_{\perp} = \frac{2 n T_{\perp}}{B_0^2}, \qquad
\frac{T_{\perp}}{T_{\parallel}} = \frac{\beta_{\perp}}{\beta_{\parallel}} .
```

The particles are sampled with a reproducible random sequence per chunk.  

`config.toml` has $`\beta_{\parallel} = 5`$ and $`\beta_{\perp} = 0.5`$, so that $`T_{\perp} / T_{\parallel} = 0.1`$, and the isotropic electrons have $`\beta_e = 0.5`$.  
The linear theory gives the maximum growth rate $`\gamma \approx 0.27`$ at $`k \approx 0.41`$, with the real frequency $`\omega \approx 0.44`$; the band is broad, with $`\gamma > 0.2`$ for $`0.2 \lesssim k \lesssim 0.8`$.  
The domain length 64 puts mode 4 ($k$ = 0.393) at the maximum.  
Without a drift, the waves propagating along $+x$ and $-x$ grow at the same rate.  
They grow from the particle noise and saturate at $`t \approx 22`$ with $`\delta B^2 / B_0^2 \approx 0.45`$; the ion betas relax from $`(\beta_{\parallel}, \beta_{\perp}) = (5, 0.5)`$ to about $(2.7, 1.2)$ at $`t = 100`$, and the waves decay slowly to $`\delta B^2 / B_0^2 \approx 0.2`$.  

With $`T_{\perp} > T_{\parallel}`$ the same setup gives the ion cyclotron instability, and in two or three dimensions also the mirror instability.  

## Running  

Configure the build with `-DPICNIX_BUILD_HYBRID=ON` (the Hybrid module is off by default).  
The example is built in `<build>/example/hybrid/anisotropy`, where `config.toml` is copied; run it there:  

```sh
mpiexec -n 16 ./main.out -c config.toml -t 100.005
```

The number of MPI ranks must not exceed the number of chunks (`Cx = 16` in `config.toml`).  
The run takes 10000 steps with $`256 \times 256`$ particles, about 15 seconds on 16 cores.  
The field and fluid diagnostics write `data/field/<step>.json` and `data/fluid/<step>.json` every 50 steps ($`\Delta t_{\rm out} = 0.5`$), and the history diagnostic writes the energies every 10 steps.  
The last output is at step 10000, $t = 100$; the run then takes one more step, which is not written.  

`hybrid/unittest/config/hybrid/anisotropy.toml` is a small two-dimensional version used by the CTest suite.  

## Quicklook  

```sh
python <source>/hybrid/example/hybrid/anisotropy/quicklook.py data/profile.msgpack
```

The script needs the `picnix` package (`python/`) and reads the data with `picnix.hybrid.Run`.  
It writes three figures:  

- `anisotropy-linear.png`: the amplitudes of modes 2 to 6 against time up to $t = 50$, with the linear growth from `anisotropy-linear-theory.npz` (dashed lines) through the amplitude at $t = 10$;  
- `anisotropy-beta.png`: the parallel and perpendicular ion betas, from the pressure tensor in the rest frame of the ions, and the transverse magnetic field energy $`\delta B^2 / B_0^2`$ averaged over the domain, against time, as in Fig. 2 of Seough et al. (2015);  
- `anisotropy-propagation.png`: the $x$–$t$ diagrams of $`B_z`$, and of its parts propagating along $+x$ and $-x$.  

The mode amplitudes are the Fourier coefficients of $`B_y - i B_z`$, averaged over $y$ and $z$.  
A right-hand mode propagating along $\pm x$ is $`B_y - i B_z \propto \exp[i (\pm k x - \omega t)]`$ with $k > 0$, so it appears at the wavenumber $`\pm 2 \pi m / L_x`$ of mode $m$; the amplitude of mode $m$ combines the two, $`\sqrt{|\hat{b}_{+m}|^2 + |\hat{b}_{-m}|^2}`$.  
With `config.toml`, modes 2 to 6 grow at the rates of the linear theory within the particle noise (about 10%) up to the saturation at $`t \approx 20`$.  
The ion betas follow the particle-in-cell result for case 2 of Seough et al. (2015), where $`\beta_{\parallel} \approx 2.7`$ and $`\beta_{\perp} \approx 1.05`$ at $`t = 100`$.  
The wave energy there peaks later and lower ($`\delta B^2 / B_0^2 \approx 0.27`$ at $`t \approx 30`$) and decays to about 0.12 at $`t = 100`$.  
That run is a full particle-in-cell simulation with far more particles, and with the mass ratio 25 the electrons may resonate with the shorter waves, so the two models need not agree in detail.  
`-p` changes the file name prefix.  

## Parameters  

The grid may have any dimension; `config.toml` is one-dimensional.  
The `[parameter]` table takes the following keys; those without a default are required.  

| Key | Default | Description |
|---|---|---|
| `Nx`, `Ny`, `Nz` | `Nx` required, others 1 | Number of cells along $x$, $y$ and $z$. |
| `Cx`, `Cy`, `Cz` | `Cx` required, others 1 | Number of chunks along $x$, $y$ and $z$; `Nx`, `Ny` and `Nz` must be multiples of them. |
| `Ns` | `1` | Number of kinetic species, set by the example; leave it out, or set it to `1`. |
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
| `Npc` | required | Number of particles per cell. |
| `mie` | required | Ion-to-electron mass ratio. |
| `betae` | required | Electron plasma beta, $`\beta_e = 2 p_e / B_0^2`$. |
| `betai_para` | required | Ion plasma beta along the magnetic field, $`\beta_{\parallel} = 2 n T_{\parallel} / B_0^2`$. |
| `betai_perp` | required | Ion plasma beta across the magnetic field, $`\beta_{\perp} = 2 n T_{\perp} / B_0^2`$. |

The `[application.option]` key `random_seed` (default `42`) seeds the particle sampling.  
Each chunk draws its particles from `random_seed` and its chunk ID, so the result depends on the chunk layout but not on the number of ranks.  

The time step $`\Delta t = 0.01`$ resolves the ion cyclotron motion, and an ion at three parallel thermal speeds moves about 0.2 cells per step.  

## Linear theory  

`anisotropy-linear-theory.npz` holds the right-hand mode propagating along the magnetic field for the parameters of `config.toml`: the wavenumber `k`, the real frequency `wre` and the growth rate `wim`.  
It is the solution of the dispersion relation of bi-Maxwellian ions with a cold electron fluid of mass `1 / mie` and without the displacement current,  

```math
k^2 = \zeta^{0} \, Z(\zeta^{+})
  + \left( \frac{T_{\perp}}{T_{\parallel}} - 1 \right) \left[ 1 + \zeta^{+} Z(\zeta^{+}) \right]
  - \frac{m_{ie} \, \omega}{\omega - m_{ie}} ,
\qquad
\zeta^{0} = \frac{\omega}{k w_{\parallel}} , \quad
\zeta^{+} = \frac{\omega + 1}{k w_{\parallel}} ,
```

where $Z$ is the plasma dispersion function, $`w_{\parallel} = \sqrt{2 T_{\parallel} / m_i}`$, and $`m_{ie}`$ = `mie`.  
The isotropic electron pressure does not enter the parallel modes.  
Other parameters need a new table from a linear dispersion solver.  

## Validation  

The CTest suite runs `hybrid/unittest/config/hybrid/anisotropy.toml` in its regression, restart and decomposition tests.  
See `scripts/integration/hybrid/README.md` for further validation.  

## Reference  

J. Seough, P. H. Yoon, and J. Hwang, Simulation and quasilinear theory of proton firehose instability, Phys. Plasmas 22, 012303 (2015).
