# Hybrid Ohm Solve Through the `elliptic` Module (Draft Plan)  

Status: December 2026. Steps 1 (GS behind the interface) and 2 (native CG) done; steps 3-4 open.  

## Goal  

Hybrid solves Ohm's law for the electric field with its own SSOR2 code (`hybrid/engine/ssor2.hpp`, `engine::LegacySsor2`).  
Put the solve behind the `elliptic` interface the way PIC does for Poisson's equation:  

- one Hybrid class implements `elliptic::SolverInterface` and owns an `elliptic::ChunkAccessor` over the Hybrid arrays, as `PicPoisson` does;  
- the backends are its subclasses: the native solvers live in `hybrid/`, as `PicPoissonBasic` lives in `pic/`, and the PETSc backend derives from `elliptic::PetscInterface`, as `PicPoissonPetsc` does;  
- the application calls it through `elliptic::Solver`, and initializes and finalizes the backend with `elliptic::Solver::initialize`/`finalize`.  

## Departure from PIC  

**Run-time choice of the backend.** PIC picks PETSc whenever it is built with it.  
Hybrid picks the backend at run time (`ohm_solver`), with the GS the default in every build, because:  

- GS needs 1-3 iterations in the usual runs (below), so PETSc would mostly add overhead;  
- the Hybrid regression tests compare bitwise against GS references, and the CI matrix has a PETSc build, which would otherwise run a different solver and fail them.  

PIC could adopt the same run-time choice later; that is outside this work.  

## Why now, and what to expect  

Measured on 4 ranks with `ohm_log` (December 2026):  

| Example | d_e / dx | Tolerance | Iterations per solve | Ohm share of push time |
| --- | --- | --- | --- | --- |
| beam | 0.4 | 1e-5 | 3 | ~0.6% |
| anisotropy | 0.4 | 1e-5 | 3 | ~2% |
| vortex (2D) | ~0.8 | 1e-3 | 1 | ~7% |
| riemann1d | < 0.01 | 1e-3 | 1 | ~5% |
| circular (2D) | ~2 | 1e-3 | 18-20 | ~21% |

In a `circular` scan of `mie`, GS needs about 3 (d_e/dx) iterations per decade of tolerance (300-400 iterations to 1e-6 at d_e/dx = 20).  
The condition number is about 1 + 4 D (d_e/dx)^2, whatever the number of cells.  
GS stays the right default for the usual dx ~ d_i. A Krylov solver pays off when the grid resolves d_e (reduced mass ratio, fine grid) or in low-density regions, where d_e grows as n^(-1/2).  

## The discrete system  

For each cell and each component c = x, y, z of the electric field E:  

```math
\left(q + 2 \sum_{d} k_d\right) E_c - \sum_{d} k_d \left(E_c^{d-} + E_c^{d+}\right) = S_c ,
\qquad k_d = (c / \Delta_d)^2
```

- q (`source[..., 0]`, the charge moment) varies in space and from stage to stage; it is positive.  
- k_d is constant, per direction, and zero along a dimension without extent.  
- The three components share the operator and differ only in the right-hand side (`source[..., 1..3]`).  
- The operator is symmetric positive definite, with no null space (unlike periodic Poisson).  
- The unknown is `work_field_cell[..., 0..2]`, with a halo of width 2 (`BoundaryCopy6`, `MirrorPolicy::Cell`); the previous iterate is the initial guess.  
- Convergence: the joint relative residual of the three components, the square root of the sum over cells and components of (S - A E)^2 divided by the same sum of S^2, must fall below `ohm_tolerance`.  
- Boundaries: periodic, except `riemann1d`, which is non-periodic in x and mirrors the halo (`set_mirror_boundary`).  

## Design  

### Interface and accessor (`hybrid/`, mirroring `pic/pic_poisson.*`)  

- `HybridOhm : elliptic::SolverInterface`: binds the chunks; holds the coefficients k_d, the tolerance and the iteration limit; reports `OhmSolveStats` (iterations, relative residual, converged) and an optional per-iteration callback for `ohm_log`.  
- `HybridOhm::Accessor : elliptic::ChunkAccessor`: packs and unpacks one component of E, of the source, or the charge moment, in the flat chunk-major layout of `PicChunkAccessor`. The native backends use the chunk arrays in place instead, with the Hybrid halo exchange, as `PicPoissonBasic` does.  
- A factory `make_ohm_solver(name, ...)` that maps `"gs"`, `"cg"` and `"petsc"` to the backends; `"petsc"` in a build without PETSc is a configuration error.  
- `component::solve_ohm` keeps the moments and the source term and calls `elliptic::Solver`. `engine::OhmSolver`, `engine::OhmSolveContext` and `engine::LegacySsor2` go away; the GS kernels move to the GS backend unchanged.  

### Native backends  

- **`gs`** (default): the legacy stationary iteration, moved as is (forward sweep, halo exchange, backward sweep, halo exchange, residual), so results stay bitwise.  
- **`cg`**: preconditioned conjugate gradient on the three components together (one dot product over all of them, so the residual is the joint one of GS). Each iteration costs one halo exchange of the search direction and two reductions. Candidate preconditioners, selected by a key and compared on the `circular` `mie` scan:  
  - **block SSOR**: a forward and a backward sweep inside each chunk with zero ghost values, with no exchange in between. It is symmetric, as CG requires. Within a chunk it is as strong as SSOR with natural ordering, but it weakens as chunks get small compared with d_e. Results depend on the chunk decomposition. (PIC's `PicPoissonBasic` exchanges halos between its two sweeps, which makes that preconditioner slightly non-symmetric.)  
  - **red-black SSOR**: red, black, black, red half-sweeps with a halo exchange after each. It is symmetric, independent of the decomposition, and vectorizes, but costs 4 exchanges per application, and red-black ordering is known to be a weaker preconditioner than natural ordering (Duff and Meurant 1989).  
  - **Jacobi**: the diagonal only, as a baseline.  
  
  Red-black ordering also makes a candidate for the stationary GS itself (decomposition-independent results), but it changes the results, so it would be a new option next to the bitwise `gs`.  

### PETSc backend  

`HybridOhmPetsc`, whose implementation derives from `elliptic::PetscInterface` (as `PicPoissonPetsc::Impl` does):  

- `set_matrix()` builds the off-diagonal entries -k_d with the existing `elliptic::build_poisson_matrix_{1,2,3}d` helpers (they already take one coefficient per direction); there is no null space (the default `set_nullspace()`);  
- before each stage, the diagonal q + 2 sum k_d is written with `MatDiagonalSet(INSERT_VALUES)` from the packed charge moment, and the preconditioner is set up once;  
- three `KSPSolve` calls, one per component, through the existing scalar scatter, with a nonzero initial guess and the unpreconditioned residual norm, so that `ohm_tolerance` keeps its meaning (per component instead of joint; the difference is documented);  
- PETSc options from a `[parameter.ohm_petsc]` table, passed to `set_option` (PIC passes the whole `[application]` table; Hybrid passes only this one);  
- periodic boundaries only at first: a non-periodic chunk map is rejected at setup;  
- the mapping is rebuilt when the chunks change (setup, rebalance, restart). `elliptic::Solver::solve` calls `update_mapping` at every solve, as in PIC; a cheaper refresh can come later, for both modules.  

`elliptic/` itself should need little or no change: perhaps a helper to set the diagonal, and support for 1D/2D runs whose dimensions are not the trailing ones, if Hybrid needs it.  

### Configuration and documentation  

- `ohm_solver = "gs" | "cg" | "petsc"` (default `"gs"`); `ohm_max_iterations` and `ohm_tolerance` apply to all; the CG preconditioner key, for example `ohm_preconditioner`; `[parameter.ohm_petsc]`.  
- `docs/hybrid/models.md`: the new keys, and the text that says Ohm's law is "solved with the GS iteration".  
- `docs/build.md`: PETSc is used by Hybrid only when asked for at run time.  
- `docs/hybrid/differences.md`: the run-time choice of the backend, unlike PIC.  

## Steps  

Integration branch `experimental/hybrid-elliptic` from `develop`, one `feature/hybrid-elliptic-<step>` branch per step, squash-merged into it; the final merge into `develop` is a merge commit.  

1. **Interface with GS.** `HybridOhm`, the accessor, the factory, the GS backend (moved code), `solve_ohm` rewired, the old engine classes removed, `ohm_solver` accepting only `"gs"`. All Hybrid tests must stay bitwise (`HYBRID_COMPARE_EXACT=1`).  
2. **Native CG.** The `cg` backend with the block SSOR, red-black SSOR and Jacobi preconditioners; unit tests on manufactured periodic systems (variable diagonal, unequal spacings, inactive directions, 1 to 8 ranks, mirror boundary) against GS; the `circular` `mie` scan to choose the default preconditioner.  
3. **PETSc.** `HybridOhmPetsc`, initialize/finalize in `HybridApplication`, the options table, the periodic-only check; tolerance-based tests (manufactured systems, short `beam` and `circular` runs against GS, a restart and a rebalance), built only with PETSc, so that the CI PETSc job runs them.  
4. **Measure and wrap up.** Costs of the three backends on the `mie` scan and on `beam`; recommended PETSc options (CG with GAMG or BoomerAMG, preconditioner reuse across stages); docs, notes and `hybrid-plan.md`; PR `experimental/hybrid-elliptic` -> `develop`.  

Step 1 is a pure refactor and could land on `develop` on its own.  

### Step 2 results  

`circular` example, 4 ranks, $`t = 0.2`$, `-march=native`; mean iterations per solve and the total Ohm time:  

| `mie` | $`d_e / \Delta x`$ | tol | gs | cg + block_gs | cg + gs | cg + jacobi |
| --- | --- | --- | --- | --- | --- | --- |
| 25 | 2 | 1e-3 | 18 (0.007 s) | 6.7 (0.010 s) | 3.0 (0.007 s) | 5.4 (0.006 s) |
| 25 | 2 | 1e-6 | 45 (0.018 s) | 14 (0.019 s) | 9.0 (0.017 s) | 15 (0.014 s) |
| 1 | 10 | 1e-6 | 171 (0.061 s) | 26 (0.033 s) | 13.5 (0.022 s) | 23 (0.021 s) |
| 0.25 | 20 | 1e-6 | 326 (0.116 s) | 27 (0.033 s) | 14 (0.023 s) | 24 (0.021 s) |

`circular` on 512 x 256 cells, 16 ranks, `ohm_tolerance = 1e-5`, 6 steps:  

| `mie` | $`d_e / \Delta x`$ | gs | cg + block_gs | cg + gs | cg + jacobi |
| --- | --- | --- | --- | --- | --- |
| 100 | 8 | 364 (1.72 s) | 19 (0.28 s) | 7.7 (0.13 s) | 15 (0.13 s) |
| 25 | 16 | 1206 (5.72 s) | 25 (0.35 s) | 12.7 (0.18 s) | 25 (0.18 s) |

On the examples as configured (`beam`, `anisotropy`, `vortex`, `riemann1d`), GS and CG take the same 1-5 iterations; CG costs about twice as much per solve but stays below 1 % of the step.  

The CG loop is the variant of Chronopoulos and Gear: one global sum of three values per iteration instead of two sums. Per iteration, `"jacobi"`, `"block_gs"` and `"none"` then need one halo exchange and one global sum, and `"gs"` three halo exchanges and one global sum. On one node this saved 10-15 % of the Ohm time at the same iteration counts; the gain should grow across nodes, where a global sum costs more. The default should be revisited with multi-node runs: `"gs"` (red-black) needs about half as many global sums as Jacobi.  

The preconditioners were first named `"ssor"` and `"redblack"`; as both are Gauss-Seidel without over-relaxation (SSOR with omega = 1), they are now `"block_gs"` and `"gs"`. For the same reason the legacy SSOR2 solver is now `ohm_solver = "gs"` (`HybridOhmGs`), and `ohm_log` writes to `<basedir>/ohm/`.  

The default preconditioner is `"jacobi"`: as fast as red-black on the large runs, one halo exchange per iteration (red-black needs three), no constraint on the grid, and independent of the decomposition. GS stays the default solver, so the references stay bitwise. The CG runs of `beam` (block_gs), `circular` (gs) and `riemann1d` (jacobi) are compared with the GS references within a tolerance (`hybrid_compare_output --fixed-rtol`).  

## Open questions  

1. Key names `ohm_solver`, `ohm_preconditioner`, `[parameter.ohm_petsc]`: accepted, may be revisited.  
2. PETSc in `scripts/prepare_build_stack.sh` (`--with-petsc`), as a separate PR on `develop`: accepted, not done. Today the local PETSc is the spack one (3.21.1 with hypre, the same OpenMPI 5.0.3).  

## Later  

- Exchange only the three electric field components with one ghost layer in the CG iteration (today the halo exchange of the six field components with two layers is reused, about four times the data).  

- Move the native Krylov code shared by `PicPoissonBasic` and the Hybrid `cg` backend into `elliptic/`, once both have settled.  
- Let PIC choose its Poisson backend at run time.  
- PETSc with non-periodic (mirror) boundaries, for `riemann1d`-like runs.  
