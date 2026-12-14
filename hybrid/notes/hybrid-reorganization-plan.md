Here is a human-written summary of the reoarganization plan for the hybrid module.

This is obviously not a definitive plan and is subject to change as we go along. The goal is to make the hybrid module more maintainable and easier to understand in the long run. Whenever LLM finds any objections or better ideas, we should discuss in detail and incorporate them into the plan.

# General
We expose nix::typedefs in the hybrid module by doing
```cpp
using namespace nix;
```
as we do in pic module. Accordingly, we will remove the `nix::` prefix from all the typedefs (such as `float64`)

Currently we take care of the background magnetic field in the hybrid module. At this moment, this is unnecessary complication and we will remove it.

# File Specific Notes
## hybrid_application.cpp
The push() method is huge and contains a lot of logic that is extremely difficult to follow.
This definitely needs to be broken up into smaller methods and refactored to improve readability and maintainability. You can refer to pic_application.cpp where the push() method is much cleaner.

## hybrid_chunk.hpp
I suspect many of the internal data members may be moved to somewhere else. They are used as working storage and specific to specific schemes used, which means that each scheme may have its own data members. This is clearly coupled with refactoring of engine module.

## hybrid_chunk.cpp
I suspect solver methods should be placed here as member functions of this class. This is the pattern used in pic_chunk.cpp. Each solver or scheme handler may be passed to them as an argument.

## engine module
We should not introduce structures such as FieldState or VectorState. Have a look at the original hybrid module in which these structures were not used and simply pointers to the data were passed around. This is a much cleaner approach and avoids unnecessary complexity.

## engine/pcc2.hpp
I am not sure why we need this level of abstraction, which to me seems unnecessary.

## engine/fluid.hpp
This provides indepenent functions used in fluid solver and may better be renamed to something else, such as fluid_utils.hpp or fulid_primitives.hpp (which may be a bit confusing potentially).

## engine/field.hpp and engine/mc2.hpp
They seem to provide the core solvers for the field/moment equations. Ideally, we should make them into one or maybe two handler classes that contain working storage necessary for themselves and solve the equations.

## engine/particle.hpp
We will eventually use the boris pusher provided in nix and do some refactoring on checing the cfl condition. This is of lower priority and can be done later.

## engine/interpolation.hpp
The particle shape function and interpolation may be removed as they are already implemented in nix module. However, this should be done carefully and is thus of lower priority.

## engine/phasespeed.hpp
Possibly remove structure definitions that may be unnecessary.

## engine/moment.hpp
Perhaps we may harmonize the implementation with the similar implementation in pic module.

## engine/ohm_*.hpp and engine/ssor2.hpp
We will eventually migrate to PETSc-based solvers, so we will not do any major refactoring unless it is necessary. One possible exception is that some working storage in hybrid_chunk.hpp may be moved to the solver classes.

# Status after the model/scheme refactor (December 2026)
The refactor on `experimental/hybrid-refactor` (PRs #103–#112) addressed the notes on `hybrid_application.cpp`, `hybrid_chunk.hpp` and `hybrid_chunk.cpp` above. The layout is now:

| Part | Role |
|---|---|
| `hybrid_application.*` | common work only: configuration, model checks, chunk setup and rebalance, halo exchange, particle migration, diagnostics; `push()` builds the step parameters and calls the scheme |
| `hybrid_chunk.*` | accepted state (fluid, fields, kinetic moments, particles), serialization, halo exchange of a `HaloRequest`, physical boundaries; it owns a `Workspace` but does not know its type |
| `hybrid_model.hpp` | `Units` (`cc`, `lp`, `mie`, `gamma`), `Model` (`qntf` or `hybrid`, kinetic species, charged ion fluid, `scheme`), and the normalization of the configuration |
| `scheme/scheme.hpp` | the `Scheme` interface (create the workspace of a chunk, initialize, step) and `make_scheme()`; `QntfRk3Scheme` (`rk3.*`) and `HybridPcc2Scheme` (`pcc2.*`) |
| `scheme/workspace.*` | `StageWorkspace` (PCC2) and `Rk3Workspace`, the scratch arrays of a step and their halo requests |
| `scheme/services.hpp` | `SchemeServices`, the narrow interface through which schemes and components reach the application |
| `scheme/{phase_speed,field_fluid,ohm,kinetic}.*` | the components a scheme calls, with the per-chunk kernels that used to be `HybridChunk` methods |

Departures from the notes above:

- The solver methods were not kept as chunk member functions (the note on `hybrid_chunk.cpp`): they moved into the components, so the chunk holds no scheme-specific code and a new scheme brings its own workspace.  
- The QNTF and kinetic paths were not split into separate applications (the deferred item below): one application selects the scheme of its model, which also leaves room for the generalized hybrid model.  

Status of the general and engine notes:  

- `using namespace nix`: the module imports `nix::typedefs`, as `pic/` does (`float64` and the like need no prefix); other `nix` names such as `nix::Array4D` keep the prefix, also as in `pic/`.  
- Background magnetic field: removed.  
- `FieldState` and `VectorState`, `engine/pcc2.hpp`: removed; `engine/fluid.hpp` is now `engine/fluid_primitives.hpp`.  
- `engine/phasespeed.hpp`: `PhaseSpeedParameters` removed; the phase speed takes the fluid parameters and the grid spacing (one `GridSpacing`, which also replaces `FluxSpacing`). The application no longer builds the step parameters (`make_push_parameters()` in `scheme/scheme.cpp`).  
- `engine/field.hpp` and `engine/mc2.hpp`: the field functions are part of `engine/mc2.hpp`, and `engine::Mc2Solver` is the handler class: it owns its work arrays (face phase speeds, face fields, fluid fluxes, edge electric field) and computes the fluxes, the edge electric field and the constrained-transport update. The two edge-electric HLL functions are one with an orientation, the light speed is checked once per stage, and the unused interpolation helpers are removed.  
- Not addressed yet: `engine/moment.hpp` harmonized with `pic/`, and the particle push and shape functions of `nix` (`engine/particle.hpp`, `engine/interpolation.hpp`); both are left for the performance work.  

# Deferred Design Items
The items below were discussed during the port and deferred (December 2026). They are recorded here so that the design is not lost; none of them is scheduled yet.

## Splitting the two-fluid (QNTF) and kinetic Hybrid paths
Superseded by the model/scheme refactor (see the status above): one application with a scheme per model. The proposal is kept for the record.  

`hybrid_application.cpp` serves both models and branches on the integrator or the number of kinetic species in many places: PCC2 vs RK3, whether particles are needed, the ion charge-to-mass ratio, the phase speed, and the consistency checks of the `integrator` key.  
The proposal is to keep one `hybrid/` directory but split the application internally:

| Class | Contents |
|---|---|
| Shared base | chunks, field and fluid arrays, MC2, Ohm solver, halo exchange, `field`/`fluid`/`history` diagnostics, units |
| QNTF application | RK3, variable time step from the CFL condition, outputs and `tmax` in physical time, its own configuration parser |
| Kinetic Hybrid application | PCC2, particles, fixed `delt`, step-based particle outputs |

- Each example selects its application in `main.cpp`, so the `integrator` key and the species-count checks go away.  
- The output format stays the same, so `picnix.hybrid.Run` and the quicklooks are unaffected.  
- A model with an ion fluid plus kinetic ions would belong to the kinetic side and is not blocked by the split.  

Suggested order: first split the applications with no change in behavior (the stored regression references must stay bitwise identical), then add the variable time step to the QNTF side.

## Adaptive time step (QNTF)
Not planned: QNTF keeps a fixed `delt` (decided December 2026), which avoids physical-time outputs in `nix` and the checkpoint changes below. The design is kept for the record.  

Today `delt` is a required input, and `cfl_max` only stops a run whose Courant number exceeds it.  
Computing a fixed `delt` from the CFL condition once at the start is not enough:

- The allowed step depends on the solution (the largest phase speed, including the whistler at the grid scale), not only on the configuration.  
- Outputs are scheduled every N steps, so an arbitrary step puts outputs at awkward times.  
- A restarted run would recompute a different step from the restored state.  
- In the vortex example a step chosen from the initial state is about four times too large once shocks form.  

The design follows the legacy code: start from the output interval and halve the step until the Courant condition holds, re-checking during the run. The step only shrinks and always lands exactly on output times. This requires:

- output intervals and `tmax` given in physical time (not supported by `nix` yet);  
- virtual overrides of `increment_time()` and `is_push_needed()` (no change in `nix`);  
- saving the current step size and the next output time in the checkpoint;  
- regenerating the regression references of riemann1d, vortex and circular, whose step sequences change.  

The kinetic path keeps a fixed `delt`: PCC2 assumes it and particle outputs are scheduled in steps.

## Phase speed for the HLL dissipation
The HLL phase speed is the two-fluid fast/whistler speed at the grid Nyquist wavenumber. In kinetic runs it is several Alfvén speeds and the resulting numerical dissipation damps the particle noise too strongly, which cools the ions (a few percent energy loss in the firehose example). The choice of phase speed for kinetic runs should be revisited.

## Review findings of PR #47
Both findings of the automated review of PR #47 are fixed by #104 on the refactor branch:

- #100: a non-unit `lp` broke charge balance with kinetic ions; the kinetic charge-to-mass ratio now comes from the units (`cc / lp`).  
- #101: `Ns` was documented with a default of 0 but was required; it now defaults to 0.  
