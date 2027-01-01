"""Python extract of the Ascent test of Hybrid: compare the data published by every chunk with the
output files of the same step, which the diagnostics before `ascent` have written."""

import pathlib

import numpy as np
import picnix.hybrid
from mpi4py import MPI
from picnix.ascent import Dataset

comm = MPI.Comm.f2py(ascent_mpi_comm_id())  # noqa: F821
dataset = Dataset.from_conduit(ascent_data())  # noqa: F821
state = next(dataset.local_chunks()).node["state"]
step = int(state["cycle"])

run = picnix.hybrid.Run("data/profile.msgpack")
field = run.read_at("field", step)
fluid = run.read_at("fluid", step)
particle = run.read_at("particle", step)


def require_equal(name, actual, expected):
    if not np.array_equal(actual, expected):
        raise RuntimeError(f"step {step}: {name} differs from the output")


count = np.zeros(1 + len(particle), dtype=np.int64)
for chunk in dataset.local_chunks():
    # cells of the chunk in the output
    coords = chunk.node["coordsets/cell_coords"]
    index = []
    for axis, size in zip("zyx", chunk.E.spatial_shape):
        start = round(coords[f"origin/{axis}"] / coords[f"spacing/d{axis}"])
        index.append(slice(start, start + size))
    index = tuple(index)

    require_equal("E", chunk.E.array, field["E"][index])
    require_equal("B", chunk.B.array, field["B"][index])
    for name in ("ele", "ion"):
        for key in ("den", "vel", "pre"):
            value = getattr(getattr(chunk, name), key)
            require_equal(f"{name}.{key}", value, fluid[name][key][index])
    for species in range(len(particle)):
        moment = chunk.moment_field(f"um{species:02d}").array
        require_equal(
            "massflux", moment[..., :4], fluid["massflux"][index][..., species, :]
        )
        require_equal(
            "momflux", moment[..., 4:], fluid["momflux"][index][..., species, :]
        )

        # the particles of the chunk are some of those in the output, without the sign of the ID:
        # pickup_tracker marks particles at step 0 between the two
        rows = chunk.particles.__getattr__(f"particle{species:02d}")
        stored = np.abs(particle[species]["id"].view(np.int64))
        ids = np.abs(rows.ids)
        order = np.argsort(stored)
        found = order[np.searchsorted(stored, ids, sorter=order)]
        require_equal("id", ids, stored[found])
        require_equal("x", rows.array[:, 0:3], particle[species]["x"][found])
        require_equal("u", rows.array[:, 3:6], particle[species]["u"][found])
        count[1 + species] += len(ids)
    count[0] += int(np.prod(chunk.E.spatial_shape))

comm.Allreduce(MPI.IN_PLACE, count, op=MPI.SUM)
expected = [int(np.prod(field["E"].shape[:3])), *(len(p["id"]) for p in particle)]
if count.tolist() != expected:
    raise RuntimeError(
        f"step {step}: {count.tolist()} cells and particles, not {expected}"
    )

if comm.Get_rank() == 0:
    pathlib.Path(f"ascent_compare_{step}.txt").write_text("ok\n")
