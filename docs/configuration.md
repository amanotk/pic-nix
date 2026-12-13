# Configuration

This page describes the configuration of the fully kinetic Particle-in-Cell
(PIC) module. The keys handled by the `nix` framework, such as the grid and
chunk counts, output location, load balancing, memory limits, and checkpoints,
are described in [Application Configuration](framework/application.md).  

Start from the configuration shipped with an example, such as
[`pic/example/beam/twostream/config.toml`](https://github.com/amanotk/pic-nix/blob/main/pic/example/beam/twostream/config.toml),
rather than writing one from scratch. See [Examples](pic/examples.md) for the
available problems.  

## Basic structure

```toml
[application]
  basedir = "data"
  iomode = "mpiio"

  [application.log]
    interval = 5000

  [application.rebalance]
    interval = 10
    loglevel = 1

  [application.option]
    vectorization = "vector"
    order = 2

[[diagnostic]]
  name = "history"
  interval = 100

[[diagnostic]]
  name = "field"
  interval = 100

[parameter]
  Nx = 512
  Ny = 1
  Nz = 1
  Cx = 64
  Cy = 1
  Cz = 1
  delt = 0.01
  delh = 1.0
  # The remaining parameters depend on the selected example.
```

The grid keys `Nx`, `Ny`, `Nz`, `Cx`, `Cy`, `Cz`, `delt`, and `delh` are
required by the framework; see [Grid and chunks](framework/application.md#grid-and-chunks).  

The remaining `[parameter]` keys define the initial condition and are specific
to each example executable. Consult its `config.toml` and `main.cpp`, or its
README where one exists.  

The `[[diagnostic]]` entries select simulation output. See
[Diagnostics](diagnostics.md) for the PIC diagnostics and their parameters, and
[Diagnostics and I/O](framework/io.md) for scheduling and output layouts.  

## Output location and mode

The output location and I/O mode are framework settings. See
[Output location and mode](framework/application.md#output-location-and-mode).  

## Application options

`application.option` controls simulation implementation choices. The PIC
module reads these keys:  

| Key | Typical values | Default |
| --- | --- | --- |
| `vectorization` | `"scalar"`, `"vector"`, or a per-kernel table | `"scalar"` |
| `order` | Shape-function order from 1 through 4 | `2` |
| `pusher` | `"Boris"`, `"Vay"`, `"HigueraCary"` | `"Boris"` |
| `interpolation` | `"MC"`, `"WT"` | `"MC"` |
| `seed_type` | `"random"`, `"fixed"` | `"random"` |
| `friedman` | Friedman-filter coefficient | `0.0` |
| `cell_load` | Relative cell cost for load balancing | `1.0` |

The same table also accepts the framework options `mpi_thread_mode`,
`rank_memory_limit_gb`, `node_memory_limit_gb`, and `memory_check_interval`;
see [Framework options](framework/application.md#framework-options).  

## Checkpoints and restart

Checkpoints are handled by the framework. See
[Checkpoints and restart](framework/application.md#checkpoints-and-restart).  
