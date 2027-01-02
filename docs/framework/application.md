# Application Configuration

Every PIC-NIX simulation is an application built on the bundled
[`nix`](https://github.com/amanotk/nix) framework. The framework reads the
configuration file, decomposes the domain into chunks, balances the load
between MPI processes, and manages logging, output, and checkpoints. This page
describes the configuration keys handled by the framework; each physics module
adds its own keys on top of them. For the fully kinetic module, see
[Configuration](../configuration.md).  

## Basic structure

PIC-NIX accepts TOML and JSON configuration files. TOML is recommended for
normal use. A configuration has three required top-level sections:
`application`, `diagnostic`, and `parameter`.  

```toml
[application]
  basedir = "data"
  iomode = "mpiio"

  [application.log]
    interval = 5000

  [application.rebalance]
    interval = 10

  [application.option]
    mpi_thread_mode = "auto"
    # Module-specific options follow.

[[diagnostic]]
  name = "history"
  interval = 100

[parameter]
  Nx = 512
  Cx = 64
  delt = 0.01
  delh = 1.0
  # The remaining parameters depend on the module and the example.
```

`[application]` holds the framework settings described on this page and the
module-specific `[application.option]` keys. The `[[diagnostic]]` entries
select simulation output; see [Diagnostics and I/O](io.md) for the common
scheduling keys and output layouts. `[parameter]` defines the problem.  

Start from the configuration shipped with an example rather than writing one
from scratch.  

## Grid and chunks

The framework reads these `[parameter]` keys:  

| Key | Default | Meaning |
| --- | --- | --- |
| `Nx`, `Ny`, `Nz` | `Nx` required, `Ny` and `Nz` 1 | Global cell counts. |
| `Cx`, `Cy`, `Cz` | `Cx` required, `Cy` and `Cz` 1 | Chunk counts along each direction. |
| `delt` | required | Time step. |
| `delh` | required | Uniform cell size. |

A one- or two-dimensional run may leave out the cell and chunk counts of the
unused directions; they are filled in as 1 and stored in the profile.  

Each cell count must be divisible by its corresponding chunk count. Chunks are
the unit of work distributed between MPI processes and moved by dynamic load
balancing, so use several chunks per process.  

## Output location and mode

Two keys in `[application]` provide the top-level output configuration:  

| Key | Default | Meaning |
| --- | --- | --- |
| `basedir` | `"."` | Root directory for the run profile, log, diagnostics, and checkpoints. |
| `iomode` | `"mpiio"` | Diagnostic storage backend: `"mpiio"`, `"posix"`, or `"adios"`. |

Most examples set `basedir = "data"`. The I/O mode changes the diagnostic file
layout, while `"adios"` additionally requires an ADIOS2-enabled build. See
[Output location and I/O mode](io.md#output-location-and-io-mode) for the
resulting paths and backend details.  

When `iomode = "adios"`, `[application.adios]` accepts `steps_per_segment`,  
which defaults to `100`. A value of `0` disables rotation; otherwise each BP5  
segment is finalized after that many completed diagnostic steps, preserving  
finalized `.bp` datasets if a run is interrupted. See [ADIOS2 output](io.md#adios2-output)  
for restart and temporary-segment behavior.  

## Logging and load balancing

`application.log` controls the runtime log, which is written to
`<basedir>/log.msgpack` by default:  

| Key | Default | Meaning |
| --- | --- | --- |
| `interval` | `100` | Steps between writes of the buffered log records to the file. |
| `path` | `"."` | Log directory relative to `basedir`. |
| `prefix` | `"log"` | Log file name without the `.msgpack` extension. |

`application.rebalance.interval` controls how often dynamic load balancing is
considered. Its implementation default is 100 steps; examples commonly use a
shorter interval.  

## Performance samples

`application.performance` samples the wall-clock times of every process on some
steps and writes their statistics to the runtime log as `performance`. Without
this table nothing is sampled. Use it to find out whether some processes wait
for others:  

```toml
[application.performance]
  interval = 10
```

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` | Switch the samples off without removing the table. |
| `interval` | `100` | Steps between samples. |
| `offset` | `0` | First sampled step, less than `interval`. |

Each statistic holds the `min`, `max`, `mean`, `median`, and `p95` over the
processes, and the ranks `min_rank` and `max_rank` with the extreme values. The
times are in seconds and belong to the sampled step only. PIC records the push,
its phases, and the MPI operations, which `picnix-log-analyze` summarizes. For
Hybrid see [Performance samples](../hybrid/models.md#performance-samples).  

## Framework options

The framework reads these keys from `application.option`; physics modules add
their own keys to the same table:  

| Key | Typical values | Default |
| --- | --- | --- |
| `mpi_thread_mode` | `"auto"`, `"funneled"`, `"multiple"` | `"auto"` |
| `rank_memory_limit_gb` | Positive per-rank RSS limit in decimal GB | `0.0` (disabled) |
| `node_memory_limit_gb` | Positive per-node RSS limit in decimal GB | `0.0` (disabled) |
| `memory_check_interval` | Steps between memory checks | `100` |
| `sfc_first_axis` | `"x"`, `"y"`, `"z"` | not set |

`mpi_thread_mode = "auto"` requests MPI thread-funneled support and selects the
funneled execution path. Use `"multiple"` only when the application and MPI
runtime require MPI thread-multiple support. Memory limits are checked every
`memory_check_interval` steps; exceeding either configured limit stops the run
after finalization and returns exit status `2`.  

`sfc_first_axis` changes the order in which the chunks are divided among the
processes. Each process owns a contiguous piece of a curve through all the
chunks, and load balancing moves the ends of the pieces. By default, the curve
keeps the chunks of a process close together in all directions. With
`sfc_first_axis = "x"`, it follows whole lines of chunks along $x$, one line
after another.  

Set it to the direction in which the load varies most, such as the normal of a
shock. Dense and thin plasma then alternate along the curve, so balancing only
has to move the ends a little. With the default curve, the dense plasma of a
shock collects at one end, and balancing may not keep up with it: processes
get slower and need more memory. In a two-dimensional Hybrid shock on 1792
processes, `"x"` made the run 1.3 to 1.6 times faster. The price is a somewhat
more expensive halo exchange, so keep the default if the load is uniform. In
one dimension the option makes no difference.  

A checkpoint can only be loaded with the same `sfc_first_axis`.  

## Checkpoints and restart

Use `application.checkpoint` for periodic wall-clock checkpoints:  

```toml
[application.checkpoint]
  interval = 3600.0
  prefix = "checkpoint"
```

The interval is in seconds. Zero or an omitted section disables periodic
checkpointing. PIC-NIX rotates between `<prefix>.0` and `<prefix>.1`; loading
the logical prefix selects the latest complete slot:  

```sh
mpiexec -n 8 ./main.out -c config.toml -l checkpoint
```

Use `-s PREFIX` to save a checkpoint at normal termination. When periodic
checkpointing is enabled, the final prefix must differ from the periodic prefix
and both rotating slot names. See [Command-Line Tools](../cli.md) for the other
executable options.  

Checkpoints written before the temporary particle array was left out can still be
loaded. The smaller checkpoints written now cannot be loaded by older versions.  

A restarted run appends to the existing diagnostic output and marks where it
restarted; see [Restarts](io.md#restarts).  
