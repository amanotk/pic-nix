#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Reader of the Hybrid simulation output.

``Run.read_at(prefix, step)`` returns the grid data of a diagnostic on the global grid, with
the cell-center coordinates ``xc``, ``yc`` and ``zc``:

- ``"field"``: ``E`` and ``B``, each of shape ``(Nz, Ny, Nx, 3)`` (components x, y, z);
- ``"fluid"``: ``ele`` and ``ion``, each of shape ``(Nz, Ny, Nx, 5)``: 0 mass density,
  1-3 velocity, 4 pressure; with kinetic species also ``kin`` of shape
  ``(Nz, Ny, Nx, Ns, 10)``: 0 mass density, 1-3 momentum density, 4-9 momentum flux
  (xx, yy, zz, xy, yz, zx).

Any other diagnostic is returned as by ``picnix.Run``: ``"particle"`` gives ``upNN`` of shape
``(Np, 6)`` for each kinetic species (position and velocity), and ``read_particle_id_at`` the
particle IDs.

The arrays are views of the data read from the files.
"""

from .run import Run as _Run


def _coordinates(data):
    return {key: data[key] for key in ("xc", "yc", "zc") if key in data}


def _field(data):
    field = data["field_cell"]
    return {"E": field[..., 0:3], "B": field[..., 3:6], **_coordinates(data)}


def _fluid(data):
    fluid = data["fluid"]
    result = {"ele": fluid[..., 0:5], "ion": fluid[..., 5:10]}
    if "moment" in data:
        result["kin"] = data["moment"]
    return {**result, **_coordinates(data)}


class Run(_Run):
    """Hybrid run: the output of the ``field`` and ``fluid`` diagnostics with named arrays"""

    _converters = {"field": _field, "fluid": _fluid}

    def read_at(self, prefix, step):
        """read the data of the diagnostic ``prefix`` at ``step``

        For the ``field`` and ``fluid`` diagnostics, the arrays are returned as described in
        the module documentation; any other diagnostic is returned as stored.
        """
        data = super().read_at(prefix, step)
        name = self.get_diag_handler(prefix).get_name()
        converter = self._converters.get(name)
        return data if converter is None else converter(data)
