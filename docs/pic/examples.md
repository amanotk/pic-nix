# Examples

The fully kinetic PIC examples live under
[`pic/example/`](https://github.com/amanotk/pic-nix/tree/main/pic/example).
Each example directory builds one executable named after the directory, such
as `beam`, and contains a `config.toml` for each problem it sets up. Problems
with a README document their physical parameters and references there; this
page only lists them.  

Build an example by its target name and run it from the build directory, as in
[Getting Started](../getting-started.md):  

```sh
cmake --build build --target heatflux --parallel
cd build/example/pic/heatflux
mpiexec -n 8 ./main.out -c config.toml
```

## Documented examples

| Example | Problem |
| --- | --- |
| [`beam/twostream`](https://github.com/amanotk/pic-nix/tree/main/pic/example/beam/twostream) | Electron two-stream instability; the [Getting Started](../getting-started.md) tutorial. |
| [`heatflux`](https://github.com/amanotk/pic-nix/blob/main/pic/example/heatflux/README.md) | Whistler heat flux instability driven by an electron beam in a magnetized plasma. |
| [`anisotropy`](https://github.com/amanotk/pic-nix/blob/main/pic/example/anisotropy/README.md) | Whistler instability driven by electron temperature anisotropy. |
| [`foot`](https://github.com/amanotk/pic-nix/blob/main/pic/example/foot/README.md) | Instabilities in a collisionless shock foot: Buneman, ion-cyclotron beam (`alfven`), and Weibel scenarios. |

## Other examples

These examples have no README yet; consult their `config.toml` and `main.cpp`:  

| Example | Problem |
| --- | --- |
| [`beam/weibel`](https://github.com/amanotk/pic-nix/tree/main/pic/example/beam/weibel) | Weibel instability between counter-streaming beams. |
| [`thermal`](https://github.com/amanotk/pic-nix/tree/main/pic/example/thermal) | Thermal plasma in a uniform magnetic field. |
| [`cherenkov`](https://github.com/amanotk/pic-nix/tree/main/pic/example/cherenkov) | Drifting plasma for numerical Cherenkov radiation tests. |
| [`mrx`](https://github.com/amanotk/pic-nix/tree/main/pic/example/mrx) | Magnetic reconnection in a current sheet. |
| [`shock`](https://github.com/amanotk/pic-nix/tree/main/pic/example/shock) | Collisionless shock formed by continuous plasma injection. |
| [`fireball`](https://github.com/amanotk/pic-nix/tree/main/pic/example/fireball) | Expansion of a dense, hot plasma cloud into a background plasma. |

## Diagnostic examples

[`diagnostics/ascent`](https://github.com/amanotk/pic-nix/blob/main/pic/example/diagnostics/ascent/README.md)
shows how to attach the Ascent in-situ diagnostic to an existing PIC problem;
see also [Ascent In-Situ Diagnostics](../picnix/ascent.md).  
