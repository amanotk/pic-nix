// -*- C++ -*-
#ifndef _HYBRID_WORKSPACE_HPP_
#define _HYBRID_WORKSPACE_HPP_

#include "hybrid.hpp"

#include "engine/mc2.hpp"
#include "engine/ohm_bridge.hpp"

#include "nix/array_types.hpp"

namespace hybrid
{
///
/// Scratch storage of the time integration of one chunk.
///
/// A workspace is not part of the accepted state: it is not serialized and does not migrate with
/// its chunk. The application attaches one to every chunk after setup, restart and rebalance
/// (HybridChunk::set_workspace()). The time integration decides its type.
///
class Workspace
{
public:
  virtual ~Workspace() = default;
};

///
/// Workspace of the current PCC2 and RK3 integrators: every scratch array of a step, zero-filled
/// on allocation.
///
struct HybridWorkspace final : Workspace {
  nix::Array5D<float64> phase_cell;           ///< phase speeds at cell centers
  nix::Array4D<float64> curl_b;               ///< curl of the magnetic field
  nix::Array4D<float64> work_fluid;           ///< fluid of the stage
  nix::Array4D<float64> work_field_cell;      ///< cell-centered field of the stage
  nix::Array4D<float64> work_field_staggered; ///< staggered field of the stage
  nix::Array3D<float64> filter_scratch;       ///< one filtered component
  nix::Array4D<float64> work_conserved;       ///< conserved variables of an RK3 stage
  engine::Mc2Solver     mc2; ///< MC2 fluxes and magnetic update with their work arrays
  engine::OhmSystem     ohm; ///< Ohm moments and source term with their work arrays

  /// allocate for a chunk of dims cells (z, y, x) with boundary_margin ghost cells; has_dim
  /// (z, y, x) tells the dimensions with extent
  void allocate(const int dims[3], int boundary_margin, const bool has_dim[3])
  {
    const size_t nz = dims[0] + 2 * boundary_margin;
    const size_t ny = dims[1] + 2 * boundary_margin;
    const size_t nx = dims[2] + 2 * boundary_margin;

    phase_cell.resize({nz, ny, nx, num_phase_directions, num_phase_branches});
    curl_b.resize({nz, ny, nx, num_vector_components});
    work_fluid.resize({nz, ny, nx, num_fluid_components});
    work_field_cell.resize({nz, ny, nx, num_field_components});
    work_field_staggered.resize({nz, ny, nx, num_field_components});
    filter_scratch.resize({nz, ny, nx});
    work_conserved.resize({nz, ny, nx, num_conserved_components});

    phase_cell.fill(0);
    curl_b.fill(0);
    work_fluid.fill(0);
    work_field_cell.fill(0);
    work_field_staggered.fill(0);
    filter_scratch.fill(0);
    work_conserved.fill(0);

    mc2.allocate(dims, boundary_margin, has_dim);
    ohm.allocate(dims, boundary_margin);
  }
};
} // namespace hybrid

#endif
