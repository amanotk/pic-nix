# Examples

!!! warning "Experimental module"
    The Hybrid module is experimental, and so are its examples.

The Hybrid examples live under
[`hybrid/example/`](https://github.com/amanotk/pic-nix/tree/develop/hybrid/example).
Each directory builds the target `hybrid_<name>` into
`build/hybrid/example/<name>/main.out` and holds one `config.toml`, a
`quicklook.py` script, and a README with the physics, the run command, the
parameters, and the validation. This page only lists them. Build with
`-DPICNIX_BUILD_HYBRID=ON`, as in the [Quickstart](index.md#quickstart).  

## Hybrid model

Kinetic ions with the `pcc2` integrator. Both examples are one-dimensional and
compare the mode growth with linear theory.  

| Example | Problem |
| --- | --- |
| [`beam`](https://github.com/amanotk/pic-nix/blob/develop/hybrid/example/beam/README.md) | Electromagnetic ion beam instability: a dilute ion beam streaming through the core ions along the magnetic field. |
| [`anisotropy`](https://github.com/amanotk/pic-nix/blob/develop/hybrid/example/anisotropy/README.md) | Parallel ion firehose instability driven by a large parallel ion temperature. |

## Quasi-neutral two-fluid model

Fluid ions and electrons with the `rk3` integrator.  

| Example | Problem |
| --- | --- |
| [`circular`](https://github.com/amanotk/pic-nix/blob/develop/hybrid/example/circular/README.md) | Finite-amplitude circularly polarized wave, compared with the analytic solution. |
| [`riemann1d`](https://github.com/amanotk/pic-nix/blob/develop/hybrid/example/riemann1d/README.md) | Brio-Wu shock tube in one dimension, close to the ideal-MHD limit. |
| [`vortex`](https://github.com/amanotk/pic-nix/blob/develop/hybrid/example/vortex/README.md) | Orszag-Tang vortex in two dimensions, with the Hall effect at small scales. |
