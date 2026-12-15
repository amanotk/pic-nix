#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Reader of the PIC simulation output with named arrays.

``Run.read_at(prefix, step)`` returns:

- ``"field"``: on the global grid, with the cell-center coordinates ``xc``, ``yc`` and
  ``zc``,

  - ``E`` and ``B``, each of shape ``(Nz, Ny, Nx, 3)`` (components x, y, z);
  - ``massflux`` of shape ``(Nz, Ny, Nx, Ns, 4)``: the mass four-flux of each species,
    mass density and mass flux (t, x, y, z);
  - ``emtensor`` of shape ``(Nz, Ny, Nx, Ns, 10)``: the energy-momentum tensor of each
    species, in the order tt, xx, yy, zz, tx, ty, tz, xy, yz, zx; the components with a
    time index are divided by c (tt is the energy density over c, tx, ty and tz the
    momentum density);

- ``"particle"``: a list with one dict per species, holding the position ``x`` and the
  four-velocity ``u`` (both of shape ``(Np, 3)``) and the particle IDs ``id``
  (``(Np,)``).

Any other diagnostic is returned as by ``picnix.Run``. The arrays are views of the data
read from the files, except the particle IDs. ``picnix.moment`` derives the bulk
velocity and the pressure from the moments. ``picnix.Run`` still returns the arrays as
stored (``uf``, ``um`` and ``upNN``).
"""

from . import _named


def _field(run, prefix, step, data):
    field = data["uf"]
    moment = data["um"]
    return {
        "E": field[..., 0:3],
        "B": field[..., 3:6],
        "massflux": moment[..., 0:4],
        "emtensor": moment[..., 4:14],
        **_named.coordinates(data),
    }


class Run(_named.NamedRun):
    """PIC run: the output of the ``field`` and ``particle`` diagnostics with named
    arrays"""

    _converters = {"field": _field}
    _readers = {"particle": _named.read_particles}
