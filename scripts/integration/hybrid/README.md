# Hybrid Validation  

The Hybrid port is validated in two ways: automatically by the CTest suite, and manually against runs of the legacy Hybrid3D code with the scripts in this directory.  

## CTest Suite  

Configure with `-DBUILD_TESTING=ON`, then run:  

```bash
ctest --test-dir build -R hybrid --output-on-failure
```

Besides the unit tests of the engine kernels, the suite runs every example in `hybrid/example` and checks that:  

- the output does not depend on the MPI decomposition (`test_hybrid_*_compare_decomposition*`);  
- a restarted run continues the direct run (`test_hybrid_*_restart*`);  
- a forced change of chunk ownership leaves the output unchanged, also across a restart (`test_hybrid_beam_rebalance*`);  
- step 20 reproduces the stored reference in `hybrid/unittest/reference/` (`test_hybrid_*_regression*`; see the README there).  

The Ohm solver is the SSOR2 iteration of the legacy code; an optional PETSc backend is deferred and must solve the same discrete Ohm system.  

## Comparison With Legacy Runs  

The scripts need NumPy, h5py and the `picnix` package (`python/`), which reads the port's output, and a build of the legacy Hybrid3D code.  
The legacy code uses Gaussian units, and the port rationalized Lorentz–Heaviside units, as in PIC: the electric and magnetic fields of the port are smaller by $`\sqrt{4 \pi}`$, while densities, velocities and pressures are the same.  
The scripts convert the legacy fields accordingly.  

### Quasi-Neutral Two-Fluid Examples  

`fluid_compare.py` compares the output of a `hybrid/example` quasi-neutral two-fluid example with the corresponding legacy Hybrid3D `fluid/*` run, output by output.  
Legacy output `k * legacy_stride` is compared with port step `k * stride`.  
Differences are relative to the maximum of the legacy array, or absolute where the legacy array is zero (such as the initial electric field).  

The legacy fluid drivers never initialize the electron entropy, so their electron pressure is undefined.  
Patch the driver before building it, as described for each example below.  
Run both codes with one MPI rank; the port gives the same result with any chunk decomposition only to within the Ohm solver tolerance, so use a single chunk for the tightest comparison.  

The example configurations use the legacy settings: the legacy Ohm solver limits (50 iterations, tolerance `1e-3`), `cfl_max = 0.5` for the legacy `cfl = 0.5`, and a fixed time step that the legacy adaptive choice selects.  
The legacy code starts from the output interval `tmax / Nt` and halves the step until the Courant condition holds, and it never enlarges the step again.  
For circular it selects the port's time step from the start; for riemann1d and vortex it starts with larger steps, which the comparisons below remove.  

Along a dimension without extent the port drops the Laplacian term of the Ohm solver, which vanishes for the converged solution, while the legacy code keeps it.  
The SSOR2 iteration therefore converges at a different rate in the two codes, and with the legacy tolerance (`1e-3`) the solutions differ at that level.  
For the two-dimensional examples, run both codes with a tight Ohm tolerance as described below.  

#### Circular Wave  

Patch `fluid/circular.cpp` as follows:  

- set the entropy from the initial state in `Circular::init()`, just before `int_c2f<2>(ebc, ebh)`:  

  ```cpp
  entropy = ufp(Lbz,Lby,Lbx,4) / std::pow(ufp(Lbz,Lby,Lbx,0), gam);
  ```

- construct the Ohm solver with a tight tolerance, `T_ohm ohm(global, 1000, 1.0e-10);`.  

```bash
# legacy, with fluid/circular.cfg (writes circular.h5)
mpiexec -n 1 /path/to/hybrid3d-build/fluid/circular -c circular.cfg

# port, with Cx = Cy = 1, ohm_max_iterations = 1000 and ohm_tolerance = 1.0e-10
# in a copy of hybrid/example/qntf/circular/config.toml
mpiexec -n 1 <build>/example/qntf/circular/main.out -c config.toml -t 6.65

python3 -I scripts/integration/hybrid/fluid_compare.py \
  --legacy circular.h5 --port data --stride 4 --rtol 1e-9
```

The legacy run writes 50 outputs of 4 steps each.  
The maximum relative difference stays below $5 \times 10^{-10}$ over the five wave periods.  

#### Riemann Problem  

The legacy `fluid/riemann1d` splits the pressure equally between ions and electrons, which a single electron entropy cannot represent, because the two states have different entropies.  
The port uses cold electrons instead, so patch `fluid/riemann1d.cpp` to match:  

- in the initial state, set the electron pressure `ufp(iz,iy,ix,4)` to `0.0` and the ion pressure `ufp(iz,iy,ix,9)` to `v[4]`;  
- set `entropy = 0.0;` just before `int_c2f<2>(ebc, ebh)`.  

The legacy code also chooses its time step adaptively: starting from the output interval `tmax / Nt`, it halves the step until the Courant condition holds.  
With the original `Nt = 50`, it uses twice the port's time step for the first steps.  
Set `Nt = 3200` (one output per step, `tmax / Nt = 1.5625e-4`) in `fluid/riemann1d.cfg` so that both codes use the same fixed time step:  

```bash
# legacy, with Nt = 3200 in fluid/riemann1d.cfg (writes riemann1d.h5)
mpiexec -n 1 /path/to/hybrid3d-build/fluid/riemann1d -c riemann1d.cfg

# port, with hybrid/example/qntf/riemann1d/config.toml
mpiexec -n 1 <build>/example/qntf/riemann1d/main.out -c config.toml -t 0.5001

python3 -I scripts/integration/hybrid/fluid_compare.py \
  --legacy riemann1d.h5 --legacy-stride 64 --port data --stride 64 --rtol 1e-8
```

The maximum relative difference stays below $10^{-8}$ up to $t = 0.5$ (3200 steps), with 1 or 4 chunks.  

#### Orszag–Tang Vortex  

The legacy `lp` (0.05) is the ion inertial length at the initial density $\gamma^2$, while the port's `di` refers to unit density, so the port's `config.toml` sets `di` $= 0.05 \, \gamma$.  
The legacy code also halves its time step from twice and four times the port's value before $t \approx 0.24$.  

Patch `fluid/vortex.cpp` as follows:  

- set the entropy from the initial state in `Vortex::init()`, just before `int_c2f<2>(ebc, ebh)`:  

  ```cpp
  entropy = ufp(Lbz,Lby,Lbx,4) / std::pow(ufp(Lbz,Lby,Lbx,0), gam);
  ```

- in `main()`, replace `global.update_delt(pscalc, cfl, global.delt);` with `global.delt = 3.125e-4;`, the smallest time step that the adaptive choice reaches and the port's fixed one;  
- construct the Ohm solver with a tight tolerance, `T_ohm ohm(global, 1000, 1.0e-10);`.  

The tight tolerance is needed for the reason given above.  

```bash
# legacy, with fluid/vortex.cfg (writes vortex.h5)
mpiexec -n 1 /path/to/hybrid3d-build/fluid/vortex -c vortex.cfg

# port, with Cx = Cy = 1, ohm_max_iterations = 1000 and ohm_tolerance = 1.0e-10
# in a copy of hybrid/example/qntf/vortex/config.toml
mpiexec -n 1 <build>/example/qntf/vortex/main.out -c config.toml -t 1.0001

python3 -I scripts/integration/hybrid/fluid_compare.py \
  --legacy vortex.h5 --legacy-stride 5 --port data --stride 320 --rtol 1e-8
```

The legacy run writes 50 outputs, one every 64 steps, and the comparison uses every fifth.  
The maximum relative difference stays below $2 \times 10^{-9}$ up to $t = 1$ (3200 steps).

#### Magnetic Reconnection  

The legacy code has a single electron entropy, which cannot represent the warm electrons of a Harris sheet, and its driver leaves it at zero.  
The comparison therefore uses the limit of cold electrons, `tie = 1.0e30` in both codes.  
The legacy drift speeds also lack the factor `1 / lcs` of the Harris sheet.  
The walls differ too: the legacy code has a conducting wall, which is unstable with warm electrons, while the port rotates the state by 180 degrees about $x$.  
In `bc/conducting.hpp`, do the same:  

- in `set_efield_y`, reverse only the components `k = 1` and `k = 2`;  
- in `set_bfield_y`, reverse the components `4` and `5`;  
- in `set_fluid_y`, set the elements 3 and 8 of `A[10]` (the $z$ velocities) to `-1.0`, and `B[6] = { +1.0, -1.0, -1.0, +1.0, -1.0, -1.0}`.  

Patch `fluid/mrx.cpp` as follows:  

- in the initial state, set the electron pressure `ufp(iz,iy,ix,4)` to `0.0` and the ion pressure `ufp(iz,iy,ix,9)` to `(Ti + Te) * (ncs + nbg)`;  
- divide the drift speeds `ui` and `ue` by `lcs`;  
- add the current of the perturbation to the electron velocity: set `ufp(iz,iy,ix,kn+1)` to `(ue * ncs - 2*dA*dk*dk*cos(dk*xx)*cos(dk*yy)) / (ncs + nbg)`;  
- set `entropy = 0.0;` just before `int_c2f<2>(ebc, ebh)`;  
- in `main()`, replace `global.update_delt(pscalc, cfl, global.delt);` with `global.delt = 0.015625;`;  
- construct the Ohm solver with a tight tolerance, `T_ohm ohm(global, 1000, 1.0e-10);`.  

The tight tolerance makes the full grid slow in the legacy code (about 6 s per step on one core), so a coarse grid is used for the whole evolution:  

```bash
# legacy, with Ng = 32, Nt = 80, tmax = 40.0 and tie = 1.0e30 in fluid/mrx.cfg (writes mrx.h5)
mpiexec -n 4 /path/to/hybrid3d-build/fluid/mrx -c mrx.cfg --xdomain 4

# port, in a copy of hybrid/example/qntf/mrx/config.toml with Nx = 64, Ny = 32, Cx = Cy = 2,
# delh = 0.4, delt = 0.015625, tie = 1.0e30, ohm_max_iterations = 1000, ohm_tolerance = 1.0e-10
# and the diagnostics every 32 steps
mpiexec -n 2 <build>/example/qntf/mrx/main.out -c config.toml -t 40.001

python3 -I scripts/integration/hybrid/fluid_compare.py \
  --legacy mrx.h5 --port data --stride 32 --rtol 1e-8
```

The maximum relative difference stays below $10^{-9}$ up to $t = 40$ (2560 steps), through the onset and the fast phase of the reconnection.  

### Kinetic Examples  

The particles of the port and the legacy code come from different random sequences, so a kinetic example can only be compared statistically.  

#### Ion Temperature Anisotropy  

The legacy `kinetic/anisotropy` needs no patch; only its configuration changes.  
The legacy code requires at least two cells in every direction, so its two-dimensional run has `Nz = 2` (twice the cells and particles of the port's `Nz = 1`).  
The `chi0` hyper-resistivity of the legacy configuration has no effect, because the legacy Ohm solver never adds it to the electric field.  

A reduced two-dimensional problem (64 x 64 cells, 32 particles per cell, $t \le 20$) is enough:  

```bash
# legacy, with Nx = Ny = 64, Nz = 2, Npc = 32, tmax = 20.0, Ntf = 200,
# vpa = 0.7071067811865476 and vpe = 1.4142135623730951 in kinetic/anisotropy.cfg
# (writes field.h5 every 0.1)
mpiexec -n 16 /path/to/hybrid3d-build/kinetic/anisotropy -c anisotropy.cfg -x 4 -y 4 -z 1

# port, in a copy of hybrid/example/hybrid/anisotropy/config.toml with scheme = "pcc2" (the
# one of the legacy code), Nx = Ny = 64, Cx = Cy = 4, delh = 0.5, delt = 0.005,
# mie = 25, Npc = 32, betae = 0.02 (the legacy betae = 0.01 is the electron pressure),
# betai_para = 1, betai_perp = 4 (the thermal speeds above) and the field diagnostic
# every 20 steps
mpiexec -n 16 <build>/example/hybrid/anisotropy/main.out -c config.toml -t 20.001

python3 -I scripts/integration/hybrid/anisotropy_compare.py --legacy field.h5 --port data
```

The script sums the power of the transverse magnetic field over $`0.4 \le |k_x| \le 1`$ and fits its growth rate over $4 \le t \le 12$.  
As in `fluid_compare.py`, it divides the legacy magnetic field by $`\sqrt{4 \pi}`$.  
Both codes give 0.12 there, and the power agrees within the particle noise up to $t = 20$.  
In one dimension (`Nx = 256` with the same number of particles per $x$ cell: port `Npc = 256`, legacy `Npc = 64` on `Ny = Nz = 2`), four port and three legacy realizations with $\beta_\parallel = 0.245$ (`vpa = 0.35`, `vpe = 0.70`) gave band growth rates of $0.104 \pm 0.005$ and $0.107 \pm 0.002$ over $`0.55 \le |k_x| \le 0.85`$.  
