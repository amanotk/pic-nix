# Differences from PIC

!!! warning "Experimental module"
    The Hybrid module is experimental. This page lists where it currently
    departs from the [Framework](../framework/application.md) pages and the
    fully kinetic PIC module.

The Framework pages describe the behavior intended for every module. This page
is the single list of current departures; entries are removed as the Hybrid
module catches up, and the experimental label goes away when the list is
empty.  

## Diagnostics

- Only the `history`, `field`, and `fluid` diagnostics exist (see
  [Diagnostics](models.md#diagnostics)). There is no particle output and no
  `load`, `resource`, `pickup_tracker`, `tracker`, or `ascent` diagnostic.  
- `history.txt` records the magnetic energy and the kinetic energy of each
  kinetic species only, with no electric energy, fluid energy, or divergence
  errors.  
- The output is read with `picnix.hybrid.Run`, which returns named arrays (see
  [Reading the output](index.md#reading-the-output)). The other `picnix` tools,
  such as `picnix-hdf5-convert`, have not been tested with Hybrid output.  

## I/O

- The `adios` value of `application.iomode` is not supported: the Hybrid
  diagnostics have no ADIOS2 output. Use `mpiio` (the default) or `posix`.  

## Configuration

- The particle sampling of the kinetic examples is seeded by the
  `[application.option]` key `random_seed` (default `42`), not by the PIC key
  `seed_type`.  
- The PIC options `vectorization`, `order`, `pusher`, `interpolation`, and
  `friedman` do not apply.  
- Examples with a fixed domain (`circular`, `riemann1d`, `vortex`) derive the
  framework key `delh` from the domain length and reject a configured value.  

## Numerics

- The HLL fluxes use the fastest wave speed at the grid scale, the whistler at
  the Nyquist wavenumber. In kinetic runs this speed is several Alfvén speeds,
  and the resulting numerical dissipation damps the particle noise strongly
  enough to cool the ions: the anisotropy example loses a few percent of its
  total energy over a long run. More particles per cell reduce the loss.  
