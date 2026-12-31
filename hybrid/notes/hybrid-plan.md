# Hybrid: status and open items

The Hybrid module is experimental. This note lists what has been done since the port and what is left, so that the plan is not lost between pieces of work. It replaces the earlier reorganization notes, whose items are done or carried over below.  

## Layout

| Part | Role |
|---|---|
| `hybrid_application.*` | common work only: configuration, model checks, chunk setup and rebalance, halo exchange, particle migration, diagnostics; `push()` builds the step parameters and calls the scheme |
| `hybrid_chunk.*` | accepted state (fluid, fields, electron entropy, kinetic moments, particles), serialization, halo exchange of a `HaloRequest`, physical boundaries; it owns a `Workspace` but does not know its type |
| `hybrid_model.hpp` | `Units` (`cc`, `di`, `mie`, `gamma`), `Model` (`qntf` or `hybrid`, kinetic species, charged ion fluid, `scheme`), and the normalization of the configuration |
| `hybrid_cfgparser.hpp` | configuration checks, and the parameters an example fixes (`delh` from the domain length, `Ns` from the species count) |
| `scheme/scheme.hpp` | the `Scheme` interface (create the workspace of a chunk, initialize, step) and `make_scheme()`; `QntfRk3Scheme` (`rk3.*`), `HybridPcc2Scheme` (`pcc2.*`) and `HybridAb3Scheme` (`ab3.*`) |
| `scheme/workspace.*` | `StageWorkspace` (PCC2 and AB3) and `Rk3Workspace`, the scratch arrays of a step and their halo requests |
| `scheme/services.hpp` | `SchemeServices`, the narrow interface through which schemes and components reach the application |
| `scheme/{phase_speed,field_fluid,ohm,kinetic}.*` | the components a scheme calls |
| `ohm/` | the Ohm's law solver behind `elliptic::Solver`, as PIC's Poisson solver: `HybridOhm` (an `elliptic::SolverInterface`) and its `Accessor`, the backends (`HybridOhmGs`, `HybridOhmCg`, `HybridOhmPetsc`), and `make_ohm_solver()` (`ohm_solver`) |
| `engine/` | the numerical kernels: MC2 (`engine::Mc2Solver`), the operators of the corner magnetic field (`corner.hpp`), the Ohm moments and source term, phase speeds, fluid primitives, electron entropy advection, particle push and moments |
| `diag/` | the `history`, `field`, `fluid` and `particle` diagnostics, in the `mpiio`, `posix` and `adios` I/O modes |

## Done (December 2026)

- Model/scheme refactor (#103–#114): one application and one chunk; a scheme per model with its own workspace; halo requests; components behind `SchemeServices`; the `scheme` key.  
- Clean-ups (#115, #117): `nix::typedefs` imported as in `pic/`; the background field, `FieldState`, `VectorState` and `engine/pcc2.hpp` removed; one `GridSpacing`; `engine::Mc2Solver` as the MC2 handler class.  
- I/O: `posix` verified (#116), particle diagnostic (#118), ADIOS2 output (#119).  
- Python readers with named arrays and `picnix.moment` (#120, #121).  
- Configuration: `Ny`, `Nz`, `Cy` and `Cz` default to 1 (#122); the examples set `Ns`, and the beam and anisotropy examples take plasma betas (#123).  
- Generalized hybrid model, with a charged ion fluid next to the kinetic species; the beam example runs it with `core = "fluid"` (#124).  
- The fluid energies in `history.txt`.  
- Electron pressure as an independent variable, with the electron entropy of each cell (#145), and a constant resistivity with electron heating (#146).  
- Magnetic reconnection examples of both models, `qntf/mrx` between walls (#147, #148) and `hybrid/mrx` with two current sheets in a periodic box (#150).  
- Collisionless shock example `hybrid/shock`, with particle reflection and injection at the domain boundaries (#151).  
- The 1-2-1 filter in `nix`, for PIC as well (#153), and the operators of the magnetic field at the cell corners (#154).  
- The `ab3` scheme of the standard hybrid model: one particle push and one solution of Ohm's law per step, finite differences instead of HLL (#155), with walls and inflow in the `shock` example (#156) and a time step check of its own (#157).  

## Open items

### Numerics

- **HLL phase speed (numerical cooling).** The phase speed is the two-fluid fast/whistler speed at the grid Nyquist wavenumber, several Alfvén speeds in kinetic runs. The dissipation damps the particle noise too strongly and cools the ions: the total energy drops by about 3 % (firehose example, Npc 256) to 9 % (Npc 128), and by 0.4 % in the beam example (t = 100, Npc 512). The loss shrinks with more particles and barely changes with a finer grid. With a fluid bulk plasma (generalized hybrid) it matters more. The choice of phase speed for kinetic runs needs experiments; `history.txt` now gives the total energy directly. Further baselines: `hybrid/mrx` loses 2.4 % of its total energy by t = 40, and the default `hybrid/shock` 3.8 % of the energy inflow by t = 20 (8.3 % with cells of 0.5 and 0.9 % with cells of 0.125). The `ab3` scheme has no HLL dissipation.  
- **`ab3` scheme.** The default of the hybrid model; `pcc2` remains for an ion fluid. Left to do: a scaling test on a cluster. The Adams-Bashforth step limits the advection of the electron entropy to 3/11 of a cell per step, the strictest limit in reconnection (only a warning now); a one-step upwind scheme with the velocity at the half step would allow one cell. Later: an ion fluid, with which `pcc2` could go; a prototype works where the cells resolve the ion scale but fails at strong fluid shocks on coarser grids (#160). The reasons for the magnetic field at the cell corners are in #161. Baseline: a small `hybrid/mrx` (128 x 128 cells of 0.2, t = 25) loses 7.1 % of the released magnetic energy.  
- **Negative ion pressure.** The ion pressure of the two-fluid model is what remains of the total energy, and it can become negative where the magnetic energy dominates. `qntf/mrx` on 512 x 256 cells stops at t = 30 without resistivity; with `resistivity` of 0.003 or 0.01 it reaches t = 40, although the pressure still dips slightly below zero at times.  

### Elliptic solver

- **Ohm solve through `elliptic/`** (`hybrid-elliptic-backend.md`): native CG (default), GS and PETSc are in place. Open: the default CG preconditioner on many nodes, PETSc with non-periodic boundaries.  

### Performance

- Compile-time 1D/2D versions of the MC2 fluxes, as in `pic/` (the particle kernels, the filters and the Ohm solvers already have them).  
- The ghost layers along a dimension without extent are never set or copied; a cell is its own neighbor there (`HybridChunk::get_stride()`), and nothing may read those layers. Open: do not allocate them.  
- The particle push and the moment deposit of all the schemes use the SIMD kernels for particles sorted by cell (`engine/particle.hpp`, `engine/moment.hpp`), built from the blocks in `engine/sorted_cell.hpp`. Push, deposit, count and sort stay separate kernels. The order of the shape function (`order`, 1 to 4) is a template parameter of the kernels, as in PIC.  
- Parallel efficiency (77 % at 16 ranks for anisotropy): fewer and overlapped halo exchanges (today one per GS iteration), particle migration.  
- Benchmarks: 2D anisotropy (128 x 128, Npc 64, 16 ranks, about 36 ms/step) and 2D vortex (100 x 100, about 2.9 ms/step); per-stage times are in `log.msgpack` (`push.stage`).  

### Features and coverage

- Field output decimation.  
- The other `picnix` tools (such as `picnix-hdf5-convert`) with Hybrid output.  
- Electron heating: hyper-resistivity (electron viscosity) with its heating; the constant resistivity is in place. Numerical dissipation does not heat the electrons.  
- `hybrid/mrx` with a single current sheet between walls, and a generalized-hybrid version of the shock (both optional).  
- More generalized-hybrid examples, such as the energetic-particle problems of the legacy code (`cosmicray`, `drift`).  
- The nightly ADIOS2 job runs on `main`, so the Hybrid ADIOS2 tests first run in CI after a release merge (or by hand on `develop`).  

### Long term

- A kinetic model with the full Maxwell equations (with the displacement current) and a reduced speed of light, on the grid of `ab3`, where its implicit field solve is local; first tests are in #161.  

## Not planned

- **Adaptive time step for QNTF.** QNTF keeps a fixed `delt`: an adaptive step would need outputs scheduled in physical time in `nix`, and checkpoints that store the step. The allowed step depends on the solution (in the vortex example a step chosen from the initial state is about four times too large once shocks form), so `cfl_max` stops a run whose Courant number exceeds it instead.  
- **Separate QNTF and kinetic applications.** Superseded by one application with a scheme per model, which also leaves room for the generalized hybrid model.  
