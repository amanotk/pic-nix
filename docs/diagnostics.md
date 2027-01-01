# Diagnostics

Diagnostics control what the fully kinetic Particle-in-Cell (PIC) module
records while a simulation runs. Each `[[diagnostic]]` entry answers three
questions: what to record, when to record it, and, for some diagnostics, how
much data to retain. This page lists the PIC diagnostics and their parameters.
Scheduling, output layouts, ADIOS2, and restarts are handled by the `nix`
framework and described in [Diagnostics and I/O](framework/io.md).  

## Scheduling output

Every diagnostic accepts the common scheduling keys `interval`, `begin`, `end`,
and `prefix`; see [Scheduling output](framework/io.md#scheduling-output).
`pickup_tracker` writes no file, so its `prefix` has no effect, and `prefix`
does not rename the fixed `history.txt` and `resource.msgpack` files.  

## History

`history` is a compact text diagnostic for monitoring a run. It records the
simulation step and time, RMS divergence errors, electric and magnetic energy,
and kinetic energy for each particle species in `history.txt`. It has no
diagnostic-specific parameters.  

```toml
[[diagnostic]]
  name = "history"
  interval = 100
```

Use this diagnostic for conservation checks and quick progress inspection.
Read the file with `picnix.read_history`, which returns a two-dimensional array
with one row per output step and applies [restart markers](framework/io.md#restarts).  

## Fields and moments

`field` writes the six electromagnetic-field components together with 14
particle moments per species. The optional `decimate` parameter reduces the
spatial resolution of both arrays by block averaging. A value of `1` preserves
the full grid; `2` averages blocks of two cells along each active dimension.
Use a positive factor that divides each active local chunk dimension; otherwise
the writer may retain the original dimension.  

```toml
[[diagnostic]]
  name = "field"
  interval = 100
  decimate = 1
```

Full-resolution field output is usually the largest grid-based diagnostic.
Increase `decimate` or `interval` when only large-scale evolution is needed.  

`picnix.pic.Run` returns the fields as `E` and `B` and the moments as the mass
four-flux `massflux` and the energy-momentum tensor `emtensor` of each species
(see [Reading the Output](reading.md#moments)).  

## Particle samples

`particle` randomly samples every species. `fraction` is the fraction retained
on each output step: `0.01` writes approximately one percent, while `1.0` writes
all particles. The default is `0.01`; use a value between `0.0` and `1.0`.  

```toml
[[diagnostic]]
  name = "particle"
  interval = 1000
  fraction = 0.01
```

Particle output can grow much faster than field output. Use `fraction = 1.0`
only for small runs or when every particle is required.  

`picnix.pic.Run` returns the sample as one dict per species with the position
`x`, the four-velocity `u`, and the particle ID `id` (see
[Reading the Output](reading.md#particles)).  

## Load distribution

`load` records the estimated work associated with each chunk and the MPI rank
that owns it. It has no diagnostic-specific parameters. Use it to inspect the
effect of dynamic load balancing.  

```toml
[[diagnostic]]
  name = "load"
  interval = 1000
```

## Resource use

`resource` records chunk count, estimated memory, resident memory, and load.
The `node` and `rank` parameters independently control the amount of data:  

| Value | Result |
| --- | --- |
| Omitted | Do not include that aggregation level. |
| `"stats"` | Store summary statistics only. |
| `"full"` | Store summary statistics and every node or rank value. |

```toml
[[diagnostic]]
  name = "resource"
  interval = 1000
  node = "stats"
  rank = "full"
```

Results are appended to `resource.msgpack`. Prefer `"stats"` for large jobs;
rank-level `"full"` output grows with the MPI process count. A restarted run
keeps appending to the same file (see [Restarts](framework/io.md#restarts)).  

## Particle tracking

Tracking has two stages. `pickup_tracker` marks particles that satisfy a
spatial selection, and `tracker` writes the marked particles on later scheduled
steps. Both entries must use the same `species` index.  

`pickup_tracker` accepts:  

| Key | Default | Meaning |
| --- | --- | --- |
| `species` | `0` | Particle species to inspect. |
| `xmin`, `xmax` | Full x range | Inclusive x selection. |
| `ymin`, `ymax` | Full y range | Inclusive y selection. |
| `zmin`, `zmax` | Full z range | Inclusive z selection. |
| `fraction` | `0.0` | Probability of marking a particle inside the spatial selection. |
| `random_seed` | `0` | Seed of the random choice of that fraction. |

The choice depends only on the particle ID and `random_seed`, not on the number
of processes, so the same run marks the same particles again. Marking in the
same region at later steps therefore adds only particles that have entered it.
Use another `random_seed` for a different choice. A particle with the ID zero
is never marked.  

Because the default fraction is zero, selection requires an explicit positive
value. This example marks particles once, at the first step, and then follows
them:  

```toml
[[diagnostic]]
  name = "pickup_tracker"
  end = 0
  species = 0
  xmin = 0.0
  xmax = 100.0
  fraction = 0.001

[[diagnostic]]
  name = "tracker"
  interval = 100
  species = 0
```

Once marked, a particle remains marked, also after a restart. To track several
species, add a pair of entries for each and give every `tracker` its own
`prefix`. Place `pickup_tracker` before `tracker`, since the entries are
processed in order.  

Besides the common scheduling keys, `tracker` accepts:  

| Key | Default | Meaning |
| --- | --- | --- |
| `species` | `0` | Particle species to write. |
| `field` | `false` | Also write the electric and magnetic fields at each particle. |
| `precision` | `"double"` | `"single"` writes 32-bit values, which halves the size of all but the IDs. |

The fields are interpolated to the particle positions in the same way as in the
particle push. In PIC, the velocity is stored half a time step before the
position, and the fields are those that accelerate the particle from this
velocity in the next step: the electric field of the output step, and the
magnetic field advanced by half a step to the same time. This magnetic field
therefore differs slightly from that of the `field` diagnostic.  

The output has these datasets, where `NN` is the species index and the rows of
all of them are the same particles in the same order:  

| Dataset | Shape | Contents |
| --- | --- | --- |
| `upNN` | `(Np, 7)` | Position, four-velocity, and the bits of the 64-bit ID. |
| `ebNN` | `(Np, 6)` | Electric and magnetic fields, with `field = true`. |

The 64-bit ID does not fit in a 32-bit value. With `precision = "single"`,
`upNN` has the shape `(Np, 6)` and the IDs have their own dataset `upNN_id`, as
in the files of `iomode = "adios"` in both precisions. Keep `precision`
and `field` the same when a run is restarted with `iomode = "adios"`.  

The mark is the sign of the particle ID: the IDs of marked particles are
negative in the `tracker` output and in later `particle` output.  

## Ascent in-situ processing

The optional `ascent` diagnostic publishes simulation data to an Ascent actions
file instead of writing the normal field or particle format. `actions` is
required and is resolved relative to the simulation configuration file. Boolean
publication switches select electric field, magnetic field, moments, raw fields,
and raw particles.  

See [Ascent In-Situ Diagnostics](picnix/ascent.md) for the complete options and
runtime requirements. Hybrid has this diagnostic as well, with
[its own switches](picnix/ascent.md#hybrid).  

## Output location and I/O mode

See [Output location and I/O mode](framework/io.md#output-location-and-io-mode).  

## ADIOS2 output

See [ADIOS2 output](framework/io.md#adios2-output).  

## Restarts

See [Restarts](framework/io.md#restarts) for how restarted runs mark and hide
abandoned output.  
