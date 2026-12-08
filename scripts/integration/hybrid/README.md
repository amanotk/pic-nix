# Hybrid Reference Integration  

`reference.py` generates canonical validation fixtures from Hybrid3D commit `72abdbc`. It runs each configured beam case twice and refuses to update the fixtures unless every canonical array is exactly reproducible.  

## Requirements  

- A built Hybrid3D `kinetic/beam` executable.  
- `mpiexec`.  
- Python with NumPy and h5py.  

## Generate Fixtures  

```bash
python3 scripts/integration/hybrid/reference.py \
  --executable /path/to/hybrid3d-build/kinetic/beam \
  --output /tmp/hybrid3d-reference-runs \
  --repeats 2
```

The one-step and four-step cases use one MPI rank, an $8 \times 2 \times 2$ grid, and four particles per cell per species. Configuration, canonical NPZ data, and per-array SHA-256 manifests are stored under `reference/`.  

## Canonical Data  

- Fields and fluids retain `[time,z,y,x,component]` order.  
- Moments retain `[time,z,y,x,species,component]` order.  
- Particle IDs are decoded from raw `int64` bits and records are sorted by ID per species and time.  
- Derived arrays include legacy energy partitions, density and transverse-magnetic Fourier modes, and SSOR2 convergence history.  
- Fields are in the Gaussian units of the legacy code; the port uses rationalized Lorentz–Heaviside units, in which the electric and magnetic fields are smaller by $`\sqrt{4 \pi}`$.  

The fixtures are for validation, not initialization. The production port uses decomposition-independent initialization rather than Hybrid3D's rank-seeded random stream.  

Verify the checked-in fixture contents against their manifests without a Hybrid3D executable:  

```bash
python3 scripts/integration/hybrid/reference.py --verify-only
```

## Validate The Port  

The CTest suite exercises the Hybrid port against these fixtures and against decomposition/restart/DLB invariants. Configure with tests enabled, then run:  

```bash
ctest --test-dir build --output-on-failure
```

Important Hybrid acceptance checks include:  

- `test_hybrid_shared_state_step0_legacy` and `test_hybrid_shared_state_step1_legacy` compare a one-rank/one-chunk port run initialized from the canonical legacy state at frozen strict tolerances.  
- `test_hybrid_shared_state_ssor_legacy` compares legacy SSOR2 stage offsets, iteration counts, and rounded residual history.  
- `test_hybrid_beam_*decomposition*` compares deterministic beam output across rank counts and chunk topologies.  
- `test_hybrid_beam_restart_np*` compares continuous versus resumed output.  
- `test_hybrid_beam_rebalance_restart_np2_*` proves a forced chunk ownership change, compares fixed versus rebalanced output, and verifies restart after migration.  

The current faithful backend is the legacy SSOR2 Ohm solver. The optional elliptic/PETSc backend is intentionally deferred and must preserve the same discrete Ohm system when implemented.  

## Quasi-Neutral Two-Fluid Examples  

`fluid_compare.py` compares the output of a `hybrid/example` quasi-neutral two-fluid example with the corresponding legacy Hybrid3D `fluid/*` run, output by output.  
It needs NumPy, h5py, and msgpack.  
Legacy output `k * legacy_stride` is compared with port step `k * stride`.  
Differences are relative to the maximum of the legacy array, or absolute where the legacy array is zero (such as the initial electric field).  
The legacy code uses Gaussian units, and the port rationalized Lorentz–Heaviside units, as in PIC.  
The script therefore divides the legacy electric and magnetic fields by $`\sqrt{4 \pi}`$; densities, velocities and pressures are the same in both.  

The legacy fluid drivers never initialize the electron entropy, so their electron pressure is undefined.  
Patch the driver before building it, as described for each example below.  
Run both codes with one MPI rank; the port gives the same result with any chunk decomposition only to within the Ohm solver tolerance, so use a single chunk for the tightest comparison.  

Along a dimension without extent the port drops the Laplacian term of the Ohm solver, which vanishes for the converged solution, while the legacy code keeps it.  
The SSOR2 iteration therefore converges at a different rate in the two codes, and with the legacy tolerance (`1e-3`) the solutions differ at that level.  
For the two-dimensional examples, run both codes with a tight Ohm tolerance as described below.  

### Circular Wave  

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
# in a copy of hybrid/example/circular/config.toml
mpiexec -n 1 <build>/hybrid/example/circular/main.out -c config.toml -t 6.65

python3 -I scripts/integration/hybrid/fluid_compare.py \
  --legacy circular.h5 --port data --stride 4 --rtol 1e-9
```

The legacy run writes 50 outputs of 4 steps each.  
The maximum relative difference stays below $5 \times 10^{-10}$ over the five wave periods.  

### Riemann Problem  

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

# port, with hybrid/example/riemann1d/config.toml
mpiexec -n 1 <build>/hybrid/example/riemann1d/main.out -c config.toml -t 0.5001

python3 -I scripts/integration/hybrid/fluid_compare.py \
  --legacy riemann1d.h5 --legacy-stride 64 --port data --stride 64 --rtol 1e-8
```

The maximum relative difference stays below $10^{-8}$ up to $t = 0.5$ (3200 steps), with 1 or 4 chunks.  

### Orszag–Tang Vortex  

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
# in a copy of hybrid/example/vortex/config.toml
mpiexec -n 1 <build>/hybrid/example/vortex/main.out -c config.toml -t 1.0001

python3 -I scripts/integration/hybrid/fluid_compare.py \
  --legacy vortex.h5 --legacy-stride 5 --port data --stride 320 --rtol 1e-8
```

The legacy run writes 50 outputs, one every 64 steps, and the comparison uses every fifth.  
The maximum relative difference stays below $2 \times 10^{-9}$ up to $t = 1$ (3200 steps).

## Kinetic Examples  

The particles of the port and the legacy code come from different random sequences, so a kinetic example can only be compared statistically.  

### Ion Temperature Anisotropy  

The legacy `kinetic/anisotropy` needs no patch; only its configuration changes.  
The legacy code requires at least two cells in every direction, so its two-dimensional run has `Nz = 2` (twice the cells and particles of the port's `Nz = 1`).  
The `chi0` hyper-resistivity of the legacy configuration has no effect, because the legacy Ohm solver never adds it to the electric field.  

A reduced two-dimensional problem (64 x 64 cells, 32 particles per cell, $t \le 20$) is enough:  

```bash
# legacy, with Nx = Ny = 64, Nz = 2, Npc = 32, tmax = 20.0, Ntf = 200,
# vpa = 0.7071067811865476 and vpe = 1.4142135623730951 in kinetic/anisotropy.cfg
# (writes field.h5 every 0.1)
mpiexec -n 16 /path/to/hybrid3d-build/kinetic/anisotropy -c anisotropy.cfg -x 4 -y 4 -z 1

# port, with Nx = Ny = 64, Npc = 32 and the field diagnostic every 20 steps in a copy of
# hybrid/example/anisotropy/config.toml
mpiexec -n 16 <build>/hybrid/example/anisotropy/main.out -c config.toml -t 20.001

python3 -I scripts/integration/hybrid/anisotropy_compare.py --legacy field.h5 --port data
```

The script sums the power of the transverse magnetic field over $`0.4 \le |k_x| \le 1`$ and fits its growth rate over $4 \le t \le 12$.  
As in `fluid_compare.py`, it divides the legacy magnetic field by $`\sqrt{4 \pi}`$.  
Both codes give 0.12 there, and the power agrees within the particle noise up to $t = 20$.  
In one dimension (`Nx = 256` with the same number of particles per $x$ cell: port `Npc = 256`, legacy `Npc = 64` on `Ny = Nz = 2`), four port and three legacy realizations with $\beta_\parallel = 0.245$ (`vpa = 0.35`, `vpe = 0.70`) gave band growth rates of $0.104 \pm 0.005$ and $0.107 \pm 0.002$ over $`0.55 \le |k_x| \le 0.85`$.  
