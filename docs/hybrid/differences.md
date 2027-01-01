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

- The `ascent` diagnostic publishes the fluids and no raw fields (see
  [Ascent](../picnix/ascent.md#hybrid)).  
- The [performance samples](models.md#performance-samples) have their own
  layout, which `picnix-log-analyze` skips.  
- `history.txt` records the magnetic energy, the energies of the electron and
  ion fluids, and the kinetic energy of each kinetic species, with no electric
  energy or divergence errors. Their sum is the total energy of the model,
  which neglects the electric energy.  
- A `decimate` of `field` or `fluid` that does not divide the chunks stops the
  run at the start, where the PIC `field` diagnostic does not check it.  
- The output is read with `picnix.hybrid.Run`, which returns named arrays (see
  [Reading the Output](../reading.md)). Unlike `picnix.pic.Run`, it does so for
  the `tracker` diagnostic as well.  

## Configuration

- The particle sampling of the kinetic examples is seeded by the
  `[application.option]` key `random_seed` (default `42`), not by the PIC key
  `seed_type`.  
- The order of the shape function is the `[parameter]` key `order`, not an
  `[application.option]` key as in PIC, where a Hybrid run ignores it.  
- The PIC options `vectorization`, `pusher`, `interpolation`, and `friedman` do
  not apply.  
- Examples with a fixed domain (`circular`, `riemann1d`, `vortex`) derive the
  framework key `delh` from the domain length and reject a configured value.  
- Each example sets its number of kinetic species `Ns` (PIC configurations
  give it), so the configuration may leave it out; a different value is
  rejected.  
- The elliptic solver is chosen at run time: `ohm_solver` selects the solver
  of Ohm's law (see [Models](models.md)), and PETSc is used only with
  `ohm_solver = "petsc"`. PIC solves Poisson's equation with PETSc whenever it
  is built with PETSc.  
- PETSc does not read the command line of a Hybrid run; its options come from
  the `[parameter.ohm_petsc]` table or the `PETSC_OPTIONS` environment
  variable. PIC passes its command line to PETSc.  

## Numerics

- The HLL fluxes (every scheme but `ab3`) use the fastest wave speed at the grid scale, the whistler at
  the Nyquist wavenumber. In kinetic runs this speed is several Alfvén speeds,
  and the resulting numerical dissipation damps the particle noise strongly
  enough to cool the ions: with `pcc2`, the anisotropy example loses a few percent of its
  total energy over a long run. More particles per cell reduce the loss.  
