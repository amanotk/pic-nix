# Reading the Output

The `picnix` Python package reads the diagnostics of both modules in every I/O
mode (see [Command-Line Tools](cli.md#picnix-python-module) to install it).
Open a run through the reader of its module, passing
`<basedir>/profile.msgpack`:  

| Module | Reader | Returns |
| --- | --- | --- |
| Fully kinetic PIC | `picnix.pic.Run` | named arrays |
| Hybrid (experimental) | `picnix.hybrid.Run` | named arrays |
| Fully kinetic PIC | `picnix.Run` | the datasets as stored (`uf`, `um`, `upNN`) |

`read_at(prefix, step)` returns the data of one output step. The named
readers return the arrays below; any other diagnostic, such as `load` (or
`tracker` in PIC), is returned as stored. The arrays are views of the data read from
the files, so naming them costs no copy. `picnix.Run` keeps the stored
datasets for existing PIC scripts.  

```python
import picnix

run = picnix.pic.Run("data/profile.msgpack")
field = run.read_at("field", 200)
B = field["B"]                      # (Nz, Ny, Nx, 3)
rho = field["massflux"][..., 0]     # (Nz, Ny, Nx, Ns)
particle = run.read_at("particle", 200)
x = particle[0]["x"]                # (Np, 3), species 0
```

## Fields

The `field` diagnostic of both modules returns the electric and magnetic
fields `E` and `B`, each of shape `(Nz, Ny, Nx, 3)` with the components x, y,
z, and the cell-center coordinates `xc`, `yc`, and `zc`.  

## Moments

The kinetic moments are raw moments in the simulation frame, one set per
species along the axis `Ns`. PIC returns them with the `field` diagnostic,
Hybrid with the `fluid` diagnostic when there are kinetic species. For
particles of mass $m$, velocity $\boldsymbol{v}$, four-velocity
$`\boldsymbol{u} = \gamma \boldsymbol{v}`$, and Lorentz factor $\gamma$,
summed over the particles of a cell with the shape-function weights:  

| Key | Module | Shape | Components |
| --- | --- | --- | --- |
| `massflux` | PIC, Hybrid | `(Nz, Ny, Nx, Ns, 4)` | $`\sum m`$, $`\sum m v_x`$, $`\sum m v_y`$, $`\sum m v_z`$ |
| `emtensor` | PIC | `(Nz, Ny, Nx, Ns, 10)` | tt, xx, yy, zz, tx, ty, tz, xy, yz, zx |
| `momflux` | Hybrid | `(Nz, Ny, Nx, Ns, 6)` | $`\sum m v_i v_j`$: xx, yy, zz, xy, yz, zx |

`massflux` is the mass density and the mass flux (the momentum density in the
non-relativistic limit). In PIC it is the mass four-flux.  

`emtensor` is the energy-momentum tensor, with the components that have a time
index divided by the speed of light $c$:  

```math
T^{tt} = \sum m \gamma c, \quad
T^{ti} = \sum m u_i, \quad
T^{ij} = \sum \frac{m u_i u_j}{\gamma}.
```

$`c \, T^{tt}`$ is the energy density, including the rest mass, and $`T^{ti}`$
the momentum density.  

`momflux` is the momentum flux of the Hybrid kinetic species. It has the
component order of the spatial part of `emtensor`, which reduces to it for
non-relativistic particles.  

## Hybrid fluids

The Hybrid `fluid` diagnostic also returns the electron and ion fluids `ele`
and `ion`. Each is a dict of the mass density `den` `(Nz, Ny, Nx)`, the
velocity `vel` `(Nz, Ny, Nx, 3)`, and the pressure `pre` `(Nz, Ny, Nx)`. These
are the fluid variables themselves, not raw moments.  

## Particles

The `particle` diagnostic of both modules returns a list with one dict per
species, in species order:  

| Key | Shape | Contents |
| --- | --- | --- |
| `x` | `(Np, 3)` | position x, y, z |
| `u` | `(Np, 3)` | four-velocity $`\gamma \boldsymbol{v}`$ (PIC) or velocity (Hybrid) |
| `id` | `(Np,)` | 64-bit particle ID |

Hybrid without kinetic species returns an empty list.  

## Tracker particles

`picnix.hybrid.Run` returns the `tracker` diagnostic as a list with one dict,
that of the species of the diagnostic, with the keys of the table above. With
`field = true` it also has the electric and magnetic fields `E` and `B` at the
particles, each of shape `(Np, 3)`. `id` is
the ID without the negative sign that marks a
[tracker particle](diagnostics.md#particle-tracking). The order of the particles
changes from step to step, so sort them by ID to follow each one:  

```python
import numpy as np
import picnix

run = picnix.hybrid.Run("data/profile.msgpack")
orbit = []
for step in run.get_step("tracker"):
    particle = run.read_at("tracker", step)[0]
    orbit.append(particle["x"][np.argsort(particle["id"])])
x = np.stack(orbit)                 # (number of steps, Np, 3)
```

This needs the same particles at every step: mark them only once, before the
first `tracker` output, and note that particles can leave through an open
boundary.  

`picnix.pic.Run` and `picnix.Run` return the stored datasets: `upNN` of shape
`(Np, 7)`, whose last column holds the bits of the negative 64-bit ID, and
`ebNN` of shape `(Np, 6)` with the fields. With `precision = "single"` `upNN` has
the shape `(Np, 6)`, and `upNN_id` holds the IDs as `int64`.  

## Derived quantities

`picnix.moment` turns the moments into fluid quantities. The functions keep
the leading axes, so they apply to every cell and species at once:  

| Function | Result |
| --- | --- |
| `bulk_velocity(massflux)` | bulk velocity $`V = (\sum m \boldsymbol{v}) / \sum m`$, `(..., 3)` |
| `pressure(massflux, momflux)` | non-relativistic pressure tensor $`P_{ij} = \Pi_{ij} - \rho V_i V_j`$, `(..., 6)` in the order xx, yy, zz, xy, yz, zx |
| `momentum_flux(emtensor)` | spatial part of `emtensor` (PIC), `(..., 6)`, in the order of `momflux` |

Both `bulk_velocity` and `pressure` return NaN where the mass density is zero.
For PIC, pass `momentum_flux(emtensor)` to `pressure`; the result is the
pressure tensor only for non-relativistic species:  

```python
from picnix import moment

field = run.read_at("field", 200)
P = moment.pressure(field["massflux"], moment.momentum_flux(field["emtensor"]))
```
