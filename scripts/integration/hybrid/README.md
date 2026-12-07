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

## Circular Wave (Quasi-Neutral Two-Fluid Model)  

`circular_compare.py` compares the `hybrid/example/circular` output with a legacy Hybrid3D `fluid/circular` run, output by output.  
It needs NumPy, h5py, and msgpack.  

The legacy driver never initializes the electron entropy, so its electron pressure is undefined.  
Before building `fluid/circular`, set the entropy from the initial state in `Circular::init()`, just before `int_c2f<2>(ebc, ebh)`:  

```cpp
entropy = ufp(Lbz,Lby,Lbx,4) / std::pow(ufp(Lbz,Lby,Lbx,0), gam);
```

Run both codes with one MPI rank, the port with a single chunk:  

```bash
# legacy, with fluid/circular.cfg (writes circular.h5)
mpiexec -n 1 /path/to/hybrid3d-build/fluid/circular -c circular.cfg

# port, with Cx = Cy = 1 in a copy of hybrid/example/circular/config.toml
mpiexec -n 1 <build>/hybrid/example/circular/main.out -c config.toml -t 6.65

python3 -I scripts/integration/hybrid/circular_compare.py \
  --legacy circular.h5 --port data --stride 4 --rtol 1e-9
```

The legacy run writes 50 outputs of 4 steps each; `--stride` is the number of port steps per legacy output.  
The maximum relative difference stays near $10^{-11}$ over the five wave periods.  

