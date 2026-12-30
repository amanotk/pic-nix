# Hybrid Overview

!!! warning "Experimental module"
    The Hybrid module is experimental. Its configuration keys, output format,
    and Python interface may change without notice, and it has been validated
    on the example problems only. See
    [Differences from PIC](differences.md) for what it does not support yet.

The Hybrid module solves quasi-neutral plasma models in which the electrons are
a fluid. It is built on the same [`nix`](https://github.com/amanotk/nix)
framework as the fully kinetic PIC module, so the
[Framework](../framework/application.md) pages apply to it, apart from the
departures listed in [Differences from PIC](differences.md).  

The module provides two models, selected by the `model` key (`hybrid` or
`qntf`), which defaults to `hybrid` when there are kinetic species (`Ns > 0`)
and to `qntf` otherwise:  

| Model | Ions | Integrator | Typical use |
| --- | --- | --- | --- |
| Hybrid | Kinetic particles (`Ns > 0`) | Predictor-corrector, `pcc2`, or Adams-Bashforth, `ab3` | Ion-scale instabilities and waves |
| Quasi-neutral two-fluid | Fluid (`Ns = 0`) | Third-order Runge-Kutta, `rk3` | Fluid problems with the Hall effect and electron inertia |

In both models the electrons are a fluid with a finite mass, and the electric
field is obtained from a generalized Ohm's law at every step. See
[Models and Parameters](models.md) for the units and the configuration keys.  

## Quickstart

The Hybrid module is off by default. Configure the build with
`-DPICNIX_BUILD_HYBRID=ON` and build the circularly polarized wave example:  

```sh
cmake -S . -B build -C cmake/linux-gcc.cmake -DCMAKE_BUILD_TYPE=Release \
  -DPICNIX_BUILD_HYBRID=ON
cmake --build build --target qntf_circular --parallel
```

Each example builds a `main.out` in `build/example/<model>/<name>`, where
`<model>` is `hybrid` or `qntf`, and its `config.toml` is copied there. Run
five wave periods on four MPI processes:  

```sh
cd build/example/qntf/circular
mpiexec -n 4 ./main.out -c config.toml -t 6.65
```

The number of MPI processes must not exceed the number of chunks. The run
writes the `field` and `fluid` diagnostics and `history.txt` below `data/`.
With the `picnix` Python module installed as in
[Getting Started](../getting-started.md#install-the-analysis-module), plot the
wave against the analytic solution:  

```sh
python quicklook.py data/profile.msgpack
```

The script, copied to the build directory along with `config.toml`, writes
`circular-wave.png` and reports a relative error of
about 3% after five periods. See [Examples](examples.md) for the other
problems.  

## Reading the output

Read Hybrid output with `picnix.hybrid.Run` rather than `picnix.Run`. It reads
every I/O mode; ADIOS2 output also needs the optional `adios` extra of the
Python module (see [ADIOS2 output](../framework/io.md#adios2-output)):  

```python
import picnix

run = picnix.hybrid.Run("data/profile.msgpack")
field = run.read_at("field", 200)
fluid = run.read_at("fluid", 200)
B = field["B"]                      # (Nz, Ny, Nx, 3)
rho_i = fluid["ion"]["den"]         # (Nz, Ny, Nx)
massflux = fluid["massflux"]        # (Nz, Ny, Nx, Ns, 4), with kinetic species
particle = run.read_at("particle", 200)
x = particle[0]["x"]                # (Np, 3), kinetic species 0
```

| Diagnostic | Key | Shape | Contents |
| --- | --- | --- | --- |
| `field` | `E`, `B` | `(Nz, Ny, Nx, 3)` | x, y, z |
| `fluid` | `ele`, `ion` | dicts of `den`, `vel`, `pre` | mass density, velocity `(..., 3)`, pressure |
| `fluid` | `massflux` (only with `Ns > 0`) | `(Nz, Ny, Nx, Ns, 4)` | mass density and mass flux |
| `fluid` | `momflux` (only with `Ns > 0`) | `(Nz, Ny, Nx, Ns, 6)` | momentum flux (xx, yy, zz, xy, yz, zx) |
| `particle` | one dict per species | `x`, `u` `(Np, 3)`, `id` `(Np,)` | position, velocity, particle ID |

Both grid diagnostics also return the cell-center coordinates `xc`, `yc`, and
`zc`. [Reading the Output](../reading.md) defines the moments and describes
`picnix.moment`, which derives the bulk velocity and the pressure tensor from
them.  
