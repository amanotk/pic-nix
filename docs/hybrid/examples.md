# Examples

!!! warning "Experimental module"
    The Hybrid module is experimental, and so are its examples.

The Hybrid examples live under
[`hybrid/example/`](https://github.com/amanotk/pic-nix/tree/develop/hybrid/example),
grouped by model: `hybrid/example/hybrid/<name>` and
`hybrid/example/qntf/<name>`. Each directory builds the target `<model>_<name>`
(e.g. `qntf_mrx`) into `build/example/<model>/<name>/main.out`, and holds one `config.toml` and a
`quicklook.py` script, both copied to the build directory, and a README with
the physics, the run command, the quicklook, and the example-specific
parameters. Build with `-DPICNIX_BUILD_HYBRID=ON`, as in the
[Quickstart](index.md#quickstart); the common keys are in
[Models and Parameters](models.md). The CTest suite runs coarse versions of
these configurations, `hybrid/unittest/config/<model>/<name>.toml`; see
`scripts/integration/hybrid/README.md` for further validation.  

## Hybrid model

Kinetic ions with the `pcc2` scheme by default; `beam` with kinetic core ions,
`anisotropy` and `mrx` also run with `scheme = "ab3"`. The one-dimensional examples `beam` and
`anisotropy` compare the mode growth with linear theory.  

| Example | Problem |
| --- | --- |
| [`beam`](https://github.com/amanotk/pic-nix/blob/develop/hybrid/example/hybrid/beam/README.md) | Electromagnetic ion beam instability: a dilute ion beam streaming through the core ions along the magnetic field; the core can be kinetic or a charged fluid (generalized hybrid). |
| [`anisotropy`](https://github.com/amanotk/pic-nix/blob/develop/hybrid/example/hybrid/anisotropy/README.md) | Instabilities driven by the ion temperature anisotropy; the default is the parallel firehose instability. |
| [`mrx`](https://github.com/amanotk/pic-nix/blob/develop/hybrid/example/hybrid/mrx/README.md) | Magnetic reconnection in a pair of Harris current sheets in a periodic box. |
| [`shock`](https://github.com/amanotk/pic-nix/blob/develop/hybrid/example/hybrid/shock/README.md) | Collisionless shock driven by the reflection of a plasma flow at a conducting wall. |

## Quasi-neutral two-fluid model

Fluid ions and electrons with the `rk3` scheme.  

| Example | Problem |
| --- | --- |
| [`circular`](https://github.com/amanotk/pic-nix/blob/develop/hybrid/example/qntf/circular/README.md) | Finite-amplitude circularly polarized wave, compared with the analytic solution. |
| [`mrx`](https://github.com/amanotk/pic-nix/blob/develop/hybrid/example/qntf/mrx/README.md) | Magnetic reconnection in a Harris current sheet between walls. |
| [`riemann1d`](https://github.com/amanotk/pic-nix/blob/develop/hybrid/example/qntf/riemann1d/README.md) | Brio-Wu shock tube in one dimension, close to the ideal-MHD limit. |
| [`vortex`](https://github.com/amanotk/pic-nix/blob/develop/hybrid/example/qntf/vortex/README.md) | Orszag-Tang vortex in two dimensions, with the Hall effect at small scales. |
