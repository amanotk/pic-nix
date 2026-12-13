# Diagnostics and I/O

Diagnostics control what PIC-NIX records while a simulation runs. The `nix`
framework schedules every `[[diagnostic]]` entry, places the output, and
manages its storage backend and restarts, as described on this page. Each
physics module defines the available diagnostics and their parameters; for the
fully kinetic module, see [Diagnostics](../diagnostics.md).  

## Scheduling output

Every diagnostic requires `name`. The scheduling keys are shared:  

| Key | Default | Meaning |
| --- | --- | --- |
| `interval` | `1` | Write every this many steps. It must be positive. |
| `begin` | `0` | Do not write before this step. |
| `end` | No practical limit | Do not write after this step. |
| `prefix` | Diagnostic-dependent | Name of the dataset directory for diagnostics that write one. |

For example, this entry writes at steps 1000, 1100, ..., 10000:  

```toml
[[diagnostic]]
  name = "field"
  prefix = "field-late"
  interval = 100
  begin = 1000
  end = 10000
```

`prefix` allows multiple outputs of the same type, such as frequent
low-resolution fields and less frequent full-resolution fields. It does not
rename diagnostics written to a fixed file name, such as `history.txt`.  

## Output location and I/O mode

`application.basedir` selects the output root and defaults to the current
directory. `application.iomode` controls how prefixed diagnostic datasets are
stored:  

| Mode | Layout |
| --- | --- |
| `mpiio` | Shared files below `<basedir>/<prefix>/`. This is the default. |
| `posix` | Per-node files below `<basedir>/nodeXXXXXX/<prefix>/`. |
| `adios` | Numbered BP5 datasets at `<basedir>/<prefix>/0000.bp`; restarts add `0001.bp`, `0002.bp`, and so on. |

Each `<prefix>` directory contains BP5 dataset directories managed by ADIOS2.  
The PIC-NIX reader combines the numbered datasets into one logical time series  
and hides steps abandoned by a restart (see [Restarts](#restarts)).  

In `mpiio` and `posix` modes each output step is a `.data` file described by a  
`.json` file of the same number. The `.json` file is written last: under a  
temporary `.json.tmp` name, renamed once every rank has written its data, and  
removed before a later run rewrites the step. In `mpiio` mode a step is  
therefore complete when its `.json` file exists. In `posix` mode each node  
writes its own `.json` file, so readers use only steps whose `.json` file  
exists in every `nodeXXXXXX/` directory. Readers ignore `.json.tmp` files left  
by an interrupted run.  

A restart with fewer nodes in `posix` mode does not remove the files of the  
unused `nodeXXXXXX/` directories; remove them before reading the output.  

Every new run writes `<basedir>/profile.msgpack`. It contains the configuration,
process count, chunk mapping, and metadata used by `picnix.Run` to discover the
other outputs. Runtime logging defaults to `<basedir>/log.msgpack` and can be
relocated with `application.log.path` and `application.log.prefix`; see
[Logging and load balancing](application.md#logging-and-load-balancing).  

## ADIOS2 output

ADIOS2 requires a build with `PICNIX_ENABLE_ADIOS2=ON`. Select it at runtime and
optionally pass scalar BP5 parameters directly under `application.adios`:  

```toml
[application]
  basedir = "data"
  iomode = "adios"

  [application.adios]
    AsyncWrite = true
```

The engine is always BP5. Install the optional Python reader with:  

```sh
uv pip install --python .venv -e "./python[adios]"
```

ADIOS2 segments remain open as `.bp.tmp` directories while a run is active.  
Segments are finalized every 100 completed ADIOS2 diagnostic steps by default.  
Override this with `steps_per_segment`, or set it to `0` to disable rotation:  

```toml
[application.adios]
  AsyncWrite = true
  steps_per_segment = 100
```

At a rotation boundary PIC-NIX closes the current engine, renames the temporary  
directory to `.bp`, and opens the next segment only when the next diagnostic  
step is written.  

A restart never modifies existing segments. A `.bp.tmp` left by an interrupted  
run is kept as it is, because it may still hold recoverable data, and its index  
is treated as used: the restarted run continues from the highest existing  
`.bp` or `.bp.tmp` index plus one. Segment indices may therefore contain gaps.  
Readers ignore `.bp.tmp` directories.  

Each segment carries four attributes: `segment_index`; `restart_step`, the  
checkpoint step the run restarted from, or `-1` for a fresh run;  
`run_first_segment`, the index of the first segment written by the run; and  
`segment_start_step`, the first simulation step written to the segment. All  
segments of one run share `restart_step` and `run_first_segment`.  

Raw MPI-I/O and POSIX field or particle diagnostics can instead be converted to
HDF5; see [HDF5 Converter](../picnix/hdf5-converter.md).  

## Restarts

A run restarted from the checkpoint at step `R` starts its diagnostics at step  
`R` again, so earlier output from step `R` onward belongs to an abandoned run.  
PIC-NIX never deletes or rewrites earlier output on a restart; instead it marks  
where each restarted run begins, and the readers hide the abandoned records:  

| Output | Restart marker |
| --- | --- |
| `history.txt` | Comment line `# restart_step = R` before the first new line. |
| `resource.msgpack`, `log.msgpack` | Record `{"step": R, "restart": {"restart_step": R, ...}}` before the first new record. |
| ADIOS2 segments | First segment of the run: `restart_step` is `R` and `run_first_segment` changes. |

The rule is the same for every output: a marker hides every earlier record  
whose step is at or after `R`. If a restarted run stops before the abandoned  
run's last step, the remaining abandoned steps stay hidden. Restarting twice  
from the same checkpoint keeps only the latest attempt.  

`picnix.Run` (for ADIOS2 output), `picnix.read_history`,  
`picnix.utils.find_record_from_msgpack`, and `picnix-log-analyze` apply this  
rule. Other tools see every record: `numpy.loadtxt` skips the marker line as a  
comment but keeps duplicate steps.  

Only a fresh run removes `history.txt` and `resource.msgpack`, at the  
diagnostic's `begin` step, and `log.msgpack` at startup. Raw MPI-I/O and POSIX  
per-step files are written again for the steps a restarted run repeats; steps  
after the restarted run's last output step are not hidden.  
