# Hybrid regression reference

This directory holds the output that the `test_hybrid_*_regression_*` tests compare against.  
Each subdirectory `<model>/<name>/` is step 20 of a run: the `field` and `fluid` diagnostics, each as `<diag>/<step>.json` plus its raw `<diag>/<step>.data`:

| Directory | Configuration |
|---|---|
| `hybrid/anisotropy/` | `hybrid/unittest/config/hybrid/anisotropy.toml` |
| `hybrid/beam/` | `hybrid/unittest/config/hybrid/beam.toml` |
| `hybrid/beam_np4/` | `hybrid/unittest/config/hybrid/beam_np4.toml` |
| `hybrid/beam_fluid/` | `hybrid/unittest/config/hybrid/beam_fluid.toml` |
| `hybrid/mrx/` | `hybrid/unittest/config/hybrid/mrx.toml` |
| `hybrid/mrx_ab3/` | `hybrid/unittest/config/hybrid/mrx_ab3.toml` |
| `hybrid/resistive_decay_ab3/` | `hybrid/unittest/config/hybrid/resistive_decay_ab3.toml` |
| `hybrid/shock/` | `hybrid/unittest/config/hybrid/shock.toml` |
| `hybrid/shock_ab3/` | `hybrid/unittest/config/hybrid/shock_ab3.toml` |
| `qntf/circular/` | `hybrid/unittest/config/qntf/circular.toml` |
| `qntf/entropy_wave/` | `hybrid/unittest/config/qntf/entropy_wave.toml` |
| `qntf/mrx/` | `hybrid/unittest/config/qntf/mrx.toml` |
| `qntf/resistive_decay/` | `hybrid/unittest/config/qntf/resistive_decay.toml` |
| `hybrid/resistive_decay_kinetic/` | `hybrid/unittest/config/hybrid/resistive_decay_kinetic.toml` |
| `qntf/riemann1d/` | `hybrid/unittest/config/qntf/riemann1d.toml` |
| `qntf/vortex/` | `hybrid/unittest/config/qntf/vortex.toml` |

The tests compare every dataset of both diagnostics with `hybrid_compare_output`.  
Each element must satisfy $`|a - b| \le r_{tol} \max |a|`$, where the maximum runs over the dataset and $`r_{tol}`$ is `HYBRID_REFERENCE_RTOL` (`1.0e-12`) in `hybrid/unittest/CMakeLists.txt`.  
The tolerance only absorbs round-off from different compilers and flags (e.g. FMA with `-march=native` gives about `1e-15`).  
Any change to the numerical scheme should show up as a failure.

The beam, anisotropy, shock and `hybrid/mrx` initializations, with their `ab3` variants, draw particles with the standard library's random distributions (`std::normal_distribution` and friends, through `nix/random.hpp`).  
These are implementation-defined, so their references are tied to libstdc++ (GCC's standard library).  
A build against another standard library, such as libc++, generates different particles and is not expected to match.

## Checking a refactor bitwise

A behavior-preserving change should reproduce the reference exactly on the machine that generated it.  
To require bitwise-identical output, run the tests with

```sh
HYBRID_COMPARE_EXACT=1 ctest --test-dir <build> -R hybrid
```

## Regenerating the reference

Regenerate the reference only for an intended change of the numerical result, and explain the change in the commit message.  
From a build directory configured with `-DPICNIX_BUILD_HYBRID=ON`:

```sh
mkdir -p run && cd run
mpiexec -n 1 <build>/example/hybrid/beam/main.out -c <src>/hybrid/unittest/config/hybrid/beam.toml -t 0.205
for diag in field fluid; do
  mkdir -p <src>/hybrid/unittest/reference/hybrid/beam/$diag
  command cp -f data/$diag/00000020.json data/$diag/00000020.data <src>/hybrid/unittest/reference/hybrid/beam/$diag/
done
```

Repeat with `config/hybrid/beam_np4.toml` for `hybrid/beam_np4/`, and with `config/hybrid/beam_fluid.toml` and `-t 0.2001` for `hybrid/beam_fluid/`.  
Diagnostics run before each push, so `-t 0.205` writes steps 0 to 20.

For `qntf/circular/`, run `<build>/example/qntf/circular/main.out -c <src>/hybrid/unittest/config/qntf/circular.toml -t 0.68` and copy the same files.  
For `qntf/riemann1d/`, do the same with `<build>/example/qntf/riemann1d/main.out -c <src>/hybrid/unittest/config/qntf/riemann1d.toml -t 0.0196`.  
For `qntf/vortex/`, do the same with `<build>/example/qntf/vortex/main.out -c <src>/hybrid/unittest/config/qntf/vortex.toml -t 0.0501`.  
For `qntf/mrx/`, do the same with `<build>/example/qntf/mrx/main.out -c <src>/hybrid/unittest/config/qntf/mrx.toml -t 0.1001`.  
For `hybrid/anisotropy/`, do the same with `<build>/example/hybrid/anisotropy/main.out -c <src>/hybrid/unittest/config/hybrid/anisotropy.toml -t 0.1001`.  
For `hybrid/mrx/`, do the same with `<build>/example/hybrid/mrx/main.out -c <src>/hybrid/unittest/config/hybrid/mrx.toml -t 0.1001`.  
For `hybrid/mrx_ab3/`, do the same with `config/hybrid/mrx_ab3.toml`.  
For `hybrid/shock/`, do the same with `<build>/example/hybrid/shock/main.out -c <src>/hybrid/unittest/config/hybrid/shock.toml -t 0.1001`.  
For `hybrid/shock_ab3/`, do the same with `config/hybrid/shock_ab3.toml`.  
For `qntf/entropy_wave/`, a test problem in `hybrid/unittest/`, do the same with `<build>/hybrid/unittest/hybrid_entropy_wave -c <src>/hybrid/unittest/config/qntf/entropy_wave.toml -t 0.0501`.  
For `qntf/resistive_decay/`, `hybrid/resistive_decay_kinetic/` and `hybrid/resistive_decay_ab3/`, do the same with `<build>/hybrid/unittest/hybrid_resistive_decay`, the three configurations above and `-t 0.1001`.  
The two-fluid (`qntf/`) runs have no random initialization, so their references do not depend on the standard library.
