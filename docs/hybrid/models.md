# Models and Parameters

!!! warning "Experimental module"
    The Hybrid module is experimental. The keys and conventions on this page
    may change without notice.

## Models

Both models are quasi-neutral: the displacement current is neglected, the
charge density of the electrons balances that of the ions, and the current
density follows from Ampère's law,  

```math
\boldsymbol{J} = c \, \nabla \times \boldsymbol{B} .
```

The electrons are a fluid with the finite mass `1 / mie` relative to the ion
mass. Their pressure follows the adiabatic law along their flow: the entropy function
$`K_e = p_e / \rho_e^{\gamma}`$ varies in space and is carried with the electron
velocity $`\boldsymbol{u}_e`$,  

```math
\frac{\partial K_e}{\partial t} + \boldsymbol{u}_e \cdot \nabla K_e
  = (\gamma - 1) \frac{Q}{\rho_e^{\gamma}} ,
```

where $`Q`$ is the heating rate per unit volume, zero without
[resistivity](#resistivity). The initial $`K_e`$ is that of the electron density and pressure of the initial
state in every cell, so an example may set any nonnegative pressure; a uniform
$`K_e`$ stays uniform without heating. The electric field is the
solution of a generalized Ohm's law that includes the electron inertia; it is
an elliptic equation, solved at every step with the solver that `ohm_solver`
selects (the conjugate gradient method by default). The
magnetic field advances by Faraday's law,  

```math
\frac{\partial \boldsymbol{B}}{\partial t} = - c \, \nabla \times \boldsymbol{E} ,
```

with a constrained-transport update that keeps $`\nabla \cdot \boldsymbol{B}`$
at round-off. The fluid equations use the MC2 scheme with HLL fluxes, except with
the [`ab3` scheme](#schemes-of-the-hybrid-model). See
T. Amano, J. Comput. Phys. 366, 366 (2018) for the model and the HLL scheme.  

The `model` key selects the model. When it is omitted, it follows from `Ns`:
`hybrid` with kinetic species, `qntf` without.  

**Hybrid** (`model = "hybrid"`, `Ns > 0`). The ions are kinetic particles of
`Ns` species, and their moments (density, momentum, and stress) enter Ohm's
law and the fluid equations. Two [schemes](#schemes-of-the-hybrid-model) advance
the particles and the fields together. Usually all ions are kinetic: an
example sets the initial ion fluid density to zero, and the ion fluid is then
inactive, with a zero charge-to-mass ratio. An example that gives the ion fluid
a nonzero initial density runs the generalized hybrid model instead: the bulk
ions are a charged fluid, with the charge-to-mass ratio of the kinetic ions,
and the kinetic species are a minor population such as energetic particles
(the `beam` example with `core = "fluid"`). The run log records the model, its
time integration scheme, whether the ion fluid is charged and the
charge-to-mass ratios at the start.  

**Quasi-neutral two-fluid** (`model = "qntf"`, `Ns = 0`). Both ions and
electrons are fluids,
advanced by the third-order TVD Runge-Kutta scheme `rk3`. Ohm's law is
solved before the first step, so the initial electric field of an example only
serves as a starting guess.  

## Schemes of the hybrid model

| | `scheme = "ab3"` (default) | `scheme = "pcc2"` |
| --- | --- | --- |
| Time integration | $`\boldsymbol{E}`$ at the half step extrapolated from the last three steps (Adams-Bashforth) | Predictor and two correctors |
| Particle pushes per step | 1 | 2 |
| Solutions of Ohm's law per step | 1 | 3 |
| Magnetic field | At the cell corners | At the cell faces |
| Faraday's law | Finite differences, without dissipation | HLL, with numerical dissipation |
| Ion fluid (generalized hybrid) | No | Yes |

With an ion fluid, `scheme = "pcc2"` must be given: a run with the default scheme stops
at the start.  

With `ab3`, everything but the magnetic field is at the cell centers. A
derivative is the difference across one cell, averaged over the neighbors in the
other directions, and $`\nabla \cdot \boldsymbol{B}`$ of this kind at the cell
centers stays zero to round-off if it is zero initially. An example must
therefore set `field_staggered` at the cell corners, for instance from a vector
potential with `add_corner_magnetic()`; all the examples of the model do. The
initial electric field and electron velocity follow from Ohm's law and Ampère's
law and need not be set. The first two steps use the first- and second-order
extrapolations.  

A 1-2-1 filter smooths the ion moments after each deposit (`moment_filter`
passes) and the electric field after each solution of Ohm's law
(`electric_filter` passes). The filter of the electric field also slows down
waves of a few cells. `ab3` relies on it to keep the noise at the grid scale
low, since it has no other dissipation.  

With `ab3`, the solver of Ohm's law starts from the electric field extrapolated
from the last three solutions. This takes far fewer iterations than starting from
the last one and does not change the tolerance.  

A checkpoint of `ab3` holds the electric field and the entropy change of the
last two steps, and the last three solutions of Ohm's law. It can only be restarted
with `ab3`, with the same `delt`, and a checkpoint of `pcc2` only with `pcc2`.
Checkpoints of any Hybrid model written before `ab3` was added, and those of `ab3`
written before it kept the three solutions, cannot be restarted.  

An example with walls or an inflow has to prescribe the fields beyond the boundary in
`set_boundary_halo()`. The rules for `ab3` differ from those of `pcc2`, since the
boundary lies on cell corners; `hybrid/scheme/ab3.hpp` lists them, and the `shock`
example follows them.  

## Resistivity

`resistivity` is a constant $`\eta`$; zero, the default, switches it off. The
collisions between electrons and ions add the resistive field to Ohm's law,  

```math
\boldsymbol{E}_{\eta} = \frac{\eta}{c} \nabla \times \boldsymbol{B}
  = \frac{\eta}{c^2} \boldsymbol{J} ,
```

so the magnetic field diffuses as
$`\partial \boldsymbol{B} / \partial t = \eta \nabla^2 \boldsymbol{B}`$.
$`\eta`$ has units of length² / time and does not depend on `cc`. In units with
$`v_A = 1`$, its value is also the resistive diffusion length (`ld` in the legacy
code).  

On scales comparable to the electron inertial length $`d_e`$, the electron
inertia slows the decay of a wavenumber $`k`$ to
$`\eta k^2 / (1 + k^2 d_e^2)`$. The matching friction on the ions cancels the
resistive field, so the kinetic ions are pushed with
$`\boldsymbol{E} - \boldsymbol{E}_{\eta}`$ and the total momentum is
unchanged. The electrons take all of the Ohmic heating
$`Q = \boldsymbol{E}_{\eta} \cdot \boldsymbol{J}`$.  

The resistive term is explicit: a run stops at the start unless
$`\eta \, \Delta t \sum_d 1 / \Delta x_d^2 \le 0.5`$, summed over the
dimensions with more than one cell. With `ab3` it is part of the
[Courant number](#time-step) instead. The heating and the loss of magnetic energy
agree only to the truncation error of the grid.  

## Units

Hybrid uses the rationalized Lorentz-Heaviside units of the PIC module (see
[Equations and Units](../units.md)), normalized as follows:  

- the Alfvén speed is $`v_A^2 = B^2 / \rho`$, without a factor $4 \pi$; the
  kinetic examples and `circular` set $B_0 = 1$ and the ion mass density to
  1, so that velocities are in units of the Alfvén speed;  
- the ion charge-to-mass ratio, of the kinetic ions and of the ion fluid, is
  `cc / di`, so `di` is the ion inertial length at unit ion mass density, and
  the electron charge-to-mass ratio is `-mie` times the ion one;  
- with `di = 1`, lengths are in units of the ion inertial length
  $`c / \omega_{pi}`$ and times in units of the inverse ion cyclotron
  frequency $`\Omega_{ci}^{-1}`$.  

The plasma beta is $`\beta = 2 p / B_0^2`$, and the magnetic energy density is
$`B^2 / 2`$. The fluid problems on a unit domain (`riemann1d`, `vortex`) instead
set `di` to the ion inertial length in units of the domain.  

All examples set the speed of light to `cc = 1.0e+4`.  

## Parameters

The [framework keys](../framework/application.md#grid-and-chunks) `Nx`, `Cx`,
and `delt` are required, and `Ny`, `Nz`, `Cy`, and `Cz` default to 1. `delh` is
required too, except
in examples that fix the domain length (`circular`, `riemann1d`, `vortex`):
these derive `delh` from the domain length and the largest cell count and
reject a configured `delh`.  
Each chunk must have at least 2 cells along every direction in use, the width
of the halo: for example, `Ny = 2` with `Cy = 2` is rejected. With `order` 3 or
4 the halo is 3 cells wide, and so is the smallest chunk.  

The Hybrid module reads these `[parameter]` keys:  

| Key | Default | Meaning |
| --- | --- | --- |
| `Ns` | `0` | Number of kinetic ion species. An example that fixes it fills it in, and then rejects another value. |
| `model` | `"hybrid"` if `Ns > 0`, else `"qntf"` | Model: `"qntf"` requires `Ns = 0`, `"hybrid"` requires `Ns > 0`. |
| `scheme` | `"ab3"` for `hybrid`, `"rk3"` for `qntf` | Time integration scheme; [`"ab3"` or `"pcc2"`](#schemes-of-the-hybrid-model) for `hybrid`, `"rk3"` for `qntf`. The former name `integrator` is still accepted, but not together with `scheme`. |
| `order` | `2` | Order of the [shape function](#shape-function) of the particles, from 1 to 4; `hybrid` model only. |
| `moment_filter` | `2` | Passes of the 1-2-1 filter on the ion moments; `hybrid` model only. |
| `electric_filter` | `1` for `ab3`, `2` for `pcc2` | Passes of the 1-2-1 filter on the electric field; `hybrid` model only. |
| `cc` | Required | Speed of light; positive. |
| `gamma` | Required | Adiabatic index; above one. |
| `mie` | `100.0` | Ion-to-electron mass ratio; positive. |
| `resistivity` | `0.0` | Constant [resistivity](#resistivity) $`\eta`$; nonnegative. |
| `di` | `1.0` | Ion inertial length at unit ion mass density; positive. The former name `lp` is still accepted, but not together with `di`. |
| `cfl_max` | `1.0` | Largest allowed [Courant number](#time-step); the run stops at the first step that exceeds it. |
| `ohm_solver` | `"cg"` | Solver of Ohm's law: `"cg"`, the preconditioned conjugate gradient method, `"gs"`, the symmetric Gauss-Seidel iteration (a forward and a backward sweep per iteration), or `"petsc"`, PETSc (only in a build with `PICNIX_ENABLE_PETSC=ON`, and only for a periodic domain). CG converges much faster when the grid resolves the electron inertial length. |
| `ohm_petsc` | none | Table of PETSc options of the `"petsc"` solver (an error with another solver), without the leading `-`, e.g. `pc_type = "hypre"`. The defaults are `ksp_type = "cg"`, `ksp_norm_type = "unpreconditioned"` and `pc_type = "gamg"`; `ohm_tolerance` and `ohm_max_iterations` set the tolerances. The `PETSC_OPTIONS` environment variable is read as well; the command line is not. |
| `ohm_preconditioner` | `"jacobi"` | Preconditioner of the `"cg"` solver (an error with another solver): `"jacobi"` (diagonal), `"gs"` (symmetric Gauss-Seidel in the red-black ordering; needs an even number of cells along each direction with more than one cell), `"block_gs"` (a forward and a backward Gauss-Seidel sweep within each chunk) or `"none"`. |
| `ohm_max_iterations` | `100` | Iteration limit of the Ohm's law solver. Reaching it prints a warning, and the last iterate is used. |
| `ohm_tolerance` | `1.0e-5` | Relative residual at which the Ohm's law solver stops. |
| `ohm_log` | `false` | Write the residual history of the Ohm's law solver for every step to `<basedir>/ohm/step_<n>.log` (rank 0). |

The number of GS iterations grows with the electron inertial length in
units of the grid spacing, $`d_e / \Delta x`$. Below about one, as in most of
the examples, both solvers converge in a few iterations and take about the same
time. When the grid resolves the electron scale, GS needs hundreds of
iterations or more, and CG, the default, is much faster: at $`d_e / \Delta x \approx 16`$
and `ohm_tolerance = 1.0e-5` it takes about 25 iterations with the Jacobi
preconditioner where GS takes about 1200, and the Ohm's law solve becomes 30
times faster. The two solvers stop at different residuals, so their results
agree only to about `ohm_tolerance`. The GS result also depends slightly on
the chunk decomposition, while the CG result with `"jacobi"` or `"gs"`
depends on it only through the round-off of the global sums.  

The iterations of CG still grow in proportion to $`d_e / \Delta x`$.
`ohm_solver = "petsc"` with a multigrid preconditioner keeps them nearly
constant (4 to 5 with GAMG, 2 to 3 with `pc_type = "hypre"` where PETSc has
hypre), but each step sets up the multigrid again, since the diagonal of
Ohm's law changes with the density. On grids of $`10^5`$ cells this makes it
slower than CG; it pays off for larger or stiffer problems. With GAMG, a
restart reproduces the uninterrupted run only to about `ohm_tolerance`.  

The remaining `[parameter]` keys define the initial condition and are specific
to each example; each README lists them. In `[application.option]`, Hybrid
reads `cell_load` (default `1.0`), and the kinetic examples read `random_seed`
(default `42`) for the particle sampling.  

### Time step

The time step is fixed, and `delt` must be chosen small enough by hand. The
Courant number is checked at every step. The `circular` example README shows how
to choose `delt` from the wave period.  

With `pcc2` and `rk3`, the Courant number is computed from the fastest signal
speed, including the whistler at the grid scale.  

With `ab3`, it is the ratio of `delt` to the largest stable time step of the
waves of the scheme, so that `cfl_max = 1` is the limit of stability. The fastest
wave is usually the whistler at the grid scale, together with the advection by the
electrons, and `electric_filter` makes it slower. In a plasma at rest with
$`\Delta x = 0.25 \, d_i`$ and $`m_i / m_e = 100`$, the largest
$`\Omega_i \Delta t`$ is 0.019, 0.059 and 0.092 with 0, 1 and 2 passes. In a run
with shocks or reconnection it is much smaller, since it follows the strongest
magnetic field and the fastest electrons.  

The advection of the electron entropy has a limit of its own,
$`\Delta t \sum_d |u_{e,d}| / \Delta x_d \le 3 / 11`$. `ab3` prints a warning the
first time a cell exceeds it, and goes on: fast electrons in a few cells do no harm.  

### Shape function

`order` sets the B-spline with which the particles interpolate the fields and
deposit their moments: linear (1), quadratic (2), cubic (3) or quartic (4). It
is the numbering of the PIC key of the same name. A higher order spreads a
particle over `order + 1` cells along each direction, which reduces the noise
of the moments.  

Orders 3 and 4 need 3 ghost cells instead of 2, so they cost more in the halo
exchange as well as in the particle kernels. In two-dimensional runs with 64
particles per cell on one node, a step took about 1.4 (order 3) and 1.5 (order
4) times as long as with order 2.  

A checkpoint can only be restarted with the order with which it was written.  

## Diagnostics

Hybrid provides nine diagnostics, scheduled with the common keys described in
[Scheduling output](../framework/io.md#scheduling-output):  

| Name | Output | Content |
| --- | --- | --- |
| `history` | `history.txt` | Step, time, magnetic energy $`B^2 / 2`$, the energies of the electron and ion fluids (`fluid_ele`, `fluid_ion`: $`\rho v^2 / 2 + p / (\gamma - 1)`$, zero for the inactive ion fluid of standard hybrid), and the kinetic energy of each kinetic species. |
| `field` | `<basedir>/<prefix>/` | Electric and magnetic fields at cell centers. |
| `fluid` | `<basedir>/<prefix>/` | Electron and ion fluids and, with `Ns > 0`, the moments of each kinetic species. |
| `particle` | `<basedir>/<prefix>/` | Random samples of the particles of each kinetic species: position, velocity, and ID. |
| `pickup_tracker` | None | Marks particles of a kinetic species for tracking, as in the PIC [particle tracking](../diagnostics.md#particle-tracking). |
| `tracker` | `<basedir>/<prefix>/` | Position, velocity, and ID of the marked particles, and optionally the fields at them. |
| `load` | `<basedir>/<prefix>/` | Estimated work of each chunk and the process that owns it, as in the PIC [load distribution](../diagnostics.md#load-distribution). |
| `resource` | `resource.msgpack` | Chunks, memory, and load of each node or process, with the parameters of the PIC [resource use](../diagnostics.md#resource-use). |
| `ascent` | Set by the actions | Publishes the fields, fluids, moments, and particles to [Ascent](../picnix/ascent.md#hybrid), in a build with `PICNIX_ENABLE_ASCENT=ON`. |

`field` and `fluid` take `decimate` (default `1`), which reduces the size of the
output by averages over blocks of so many cells along each dimension:  

```toml
[[diagnostic]]
  name = "fluid"
  interval = 10
  decimate = 4
```

It must divide the number of cells of a chunk along each dimension; a dimension
of the chunk with no more cells than `decimate` becomes one cell. Another value
stops the run at the start. The velocity of a fluid is averaged with its density
as the weight, so that the mass flux and the electric current are those of the
averaged cells. The pressure is the average of the pressure in the cells,
without the motions inside a block. All the other quantities are plain averages.
To write both the full grid and the averages, give two entries different
`prefix` values. With `iomode = "adios"`, keep `decimate` when a run is
restarted.  

`particle` takes `fraction`, the fraction of the particles written (default `0.01`, between
`0.0` and `1.0`), as in the PIC
[particle samples](../diagnostics.md#particle-samples). Each process samples its
own chunks with its rank as the random seed, so a sample depends on the number
of processes; with `fraction = 1.0` every particle is written in chunk order.
Without kinetic species (`Ns = 0`) `particle` writes nothing.  

`pickup_tracker` and `tracker` have the parameters of the PIC
[particle tracking](../diagnostics.md#particle-tracking), where `species` counts
the kinetic species. The velocity is the particle velocity at the same time as
the position, and with `field = true` the electric and magnetic fields are also
those of this time. In a run with `resistivity` the electric field is
$`\boldsymbol{E} - \boldsymbol{E}_{\eta}`$, which accelerates the particles, and not
the $`\boldsymbol{E}`$ of the `field` diagnostic. Next to a wall, where the push
uses other values of $`\boldsymbol{E}_{\eta}`$ outside of the domain, it can differ
slightly from the field of the push. Without kinetic species they do nothing.  

`field`, `fluid`, `particle`, `tracker`, and `load` are written in every `application.iomode`
(see
[Output location and I/O mode](../framework/io.md#output-location-and-io-mode)).
With `iomode = "adios"`, which needs a build with `PICNIX_ENABLE_ADIOS2=ON`,
each dataset becomes an ADIOS2 variable of the same name: `field_cell`,
`fluid`, and `moment` are global arrays of the chunks, and `particle` and
`tracker` write `upNN` with the IDs in `upNN_id`, as in PIC (`tracker` also `ebNN`
with `field = true`). Read the diagnostics with
`picnix.hybrid.Run`; see [Reading the Output](../reading.md).  

## Performance samples

With `[application.performance]` (see
[Performance samples](../framework/application.md#performance-samples)), the
runtime log gets a `performance` record on the sampled steps:  

| Entry | Content |
| --- | --- |
| `push.busy` | Time of the step outside of blocking MPI calls. |
| `push.wait` | Time in blocking MPI calls, which is mostly waiting for other processes. |
| `stage.<name>.elapsed`, `stage.<name>.wait` | The same for each stage of the step, such as `particle_push`, `halo`, or `ohm_reduce`; `elapsed` includes `wait`. |
| `rank.busy`, `rank.wait` | The two times of every process, only with `rank = "full"` in `[application.performance]` (default `"stats"`). |

A process with a long `busy` time holds up the others, which then have a long
`wait`. The difference between the maximum and the mean of `push.busy` is about
the time that better load balancing could save in that step.  
