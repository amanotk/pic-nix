#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Reader of the Hybrid simulation output with named arrays.

``Run.read_at(prefix, step)`` returns:

- ``"field"``: ``E`` and ``B``, each of shape ``(Nz, Ny, Nx, 3)`` (components x, y, z),
  with the cell-center coordinates ``xc``, ``yc`` and ``zc``;
- ``"fluid"``: with the same coordinates,

  - ``ele`` and ``ion``: the electron and ion fluids, each a dict of the mass density
    ``den`` ``(Nz, Ny, Nx)``, the velocity ``vel`` ``(Nz, Ny, Nx, 3)`` and the pressure
    ``pre`` ``(Nz, Ny, Nx)``;
  - with kinetic species, ``massflux`` of shape ``(Nz, Ny, Nx, Ns, 4)``: the mass
    density and mass flux of each species, and ``momflux`` of shape
    ``(Nz, Ny, Nx, Ns, 6)``: their momentum flux in the order xx, yy, zz, xy, yz, zx;

- ``"particle"``: a list with one dict per kinetic species, holding the position ``x``
  and the velocity ``u`` (both of shape ``(Np, 3)``) and the particle IDs ``id``
  (``(Np,)``);
- ``"tracker"``: a list with the same dict for the species of the diagnostic, with the
  tracker particles in no particular order; ``id`` is the ID of a particle before it was
  marked. With ``field = true`` it also holds the electric and magnetic fields ``E`` and
  ``B`` at the particles (``(Np, 3)``).

Any other diagnostic is returned as by ``picnix.Run``. The arrays are views of the data
read from the files, except the particle IDs. ``picnix.moment`` derives the bulk
velocity and the pressure from the moments.
"""

from . import _named


def _fluid_state(fluid):
    return {"den": fluid[..., 0], "vel": fluid[..., 1:4], "pre": fluid[..., 4]}


def _field(run, prefix, step, data):
    field = data["field_cell"]
    return {"E": field[..., 0:3], "B": field[..., 3:6], **_named.coordinates(data)}


def _fluid(run, prefix, step, data):
    fluid = data["fluid"]
    result = {
        "ele": _fluid_state(fluid[..., 0:5]),
        "ion": _fluid_state(fluid[..., 5:10]),
    }
    if "moment" in data:
        moment = data["moment"]
        result["massflux"] = moment[..., 0:4]
        result["momflux"] = moment[..., 4:10]
    return {**result, **_named.coordinates(data)}


class Run(_named.NamedRun):
    """Hybrid run: the output of the ``field``, ``fluid``, ``particle`` and ``tracker``
    diagnostics with named arrays"""

    _converters = {"field": _field, "fluid": _fluid, "tracker": _named.tracker}
    _readers = {"particle": _named.read_particles}
