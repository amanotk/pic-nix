// -*- C++ -*-
#ifndef _HYBRID_SCHEME_WORKSPACE_HPP_
#define _HYBRID_SCHEME_WORKSPACE_HPP_

#include "hybrid.hpp"
#include "hybrid_chunk.hpp"
#include "hybrid_workspace.hpp"

#include "engine/mc2.hpp"
#include "engine/ohm_bridge.hpp"

#include "nix/array_types.hpp"

#include <memory>

namespace hybrid
{
///
/// Scratch storage of the MC2, constrained-transport and Ohm stages, shared by the schemes:
/// the work state of a stage, the phase speeds, the filter scratch and the MC2 and Ohm work
/// arrays. Zero-filled on allocation. The PCC2 scheme uses it as it is, and AB3 extends it.
///
struct StageWorkspace : Workspace {
  nix::Array5D<float64> phase_cell;           ///< phase speeds at cell centers
  nix::Array4D<float64> curl_b;               ///< curl of the magnetic field
  nix::Array4D<float64> work_fluid;           ///< fluid of the stage
  nix::Array4D<float64> work_field_cell;      ///< cell-centered field of the stage
  nix::Array4D<float64> work_field_staggered; ///< staggered field of the stage
  nix::Array4D<float64> work_entropy;         ///< electron entropy of the stage
  nix::Array3D<float64> entropy_increment;    ///< change of the entropy over the time step
  nix::Array4D<float64> resistive_field;      ///< eta J of the stage (resistive runs)
  nix::Array4D<float64> push_field;           ///< field that accelerates the particles
  nix::Array3D<float64> filter_scratch;       ///< one filtered component
  engine::Mc2Solver     mc2; ///< MC2 fluxes and magnetic update with their work arrays
  engine::OhmSystem     ohm; ///< Ohm moments and source term with their work arrays

  /// allocate for the cells and ghost cells of a chunk
  void allocate(const HybridChunk& chunk)
  {
    const auto   dims   = chunk.get_dims();
    const int    nb     = chunk.get_boundary_margin();
    const int    d[3]   = {dims[0], dims[1], dims[2]};
    const bool   has[3] = {chunk.has_zdim(), chunk.has_ydim(), chunk.has_xdim()};
    const size_t nz     = d[0] + 2 * nb;
    const size_t ny     = d[1] + 2 * nb;
    const size_t nx     = d[2] + 2 * nb;

    phase_cell.resize({nz, ny, nx, num_phase_directions, num_phase_branches});
    curl_b.resize({nz, ny, nx, num_vector_components});
    work_fluid.resize({nz, ny, nx, num_fluid_components});
    work_field_cell.resize({nz, ny, nx, num_field_components});
    work_field_staggered.resize({nz, ny, nx, num_field_components});
    filter_scratch.resize({nz, ny, nx});
    work_entropy.resize({nz, ny, nx, 1});
    entropy_increment.resize({nz, ny, nx});
    resistive_field.resize({nz, ny, nx, num_vector_components});
    push_field.resize({nz, ny, nx, num_field_components});

    phase_cell.fill(0);
    curl_b.fill(0);
    work_fluid.fill(0);
    work_field_cell.fill(0);
    work_field_staggered.fill(0);
    filter_scratch.fill(0);
    work_entropy.fill(0);
    entropy_increment.fill(0);
    resistive_field.fill(0);
    push_field.fill(0);

    mc2.allocate(d, nb, has);
    ohm.allocate(d, nb, has);
  }

  //
  // Halo requests of the workspace arrays
  //

  static HaloRequest halo_phase_cell();           ///< phase_cell (BoundaryCopy9)
  static HaloRequest halo_edge_electric();        ///< Mc2Solver::edge_electric (BoundaryCopy6)
  static HaloRequest halo_ohm_moment();           ///< OhmSystem::moment (BoundaryCopy10)
  static HaloRequest halo_work_fluid();           ///< work_fluid (BoundaryCopy10)
  static HaloRequest halo_work_field_cell();      ///< work_field_cell (BoundaryCopy6)
  static HaloRequest halo_ohm_electric();         ///< work_field_cell, only what the solver reads
  static HaloRequest halo_work_entropy();         ///< work_entropy (BoundaryCopy1)
  static HaloRequest halo_faraday_electric();     ///< work_field_cell, only for the curl of E
  static HaloRequest halo_push_field();           ///< push_field (BoundaryCopy6)
  static HaloRequest halo_work_field_staggered(); ///< work_field_staggered (BoundaryCopy6)
};

///
/// Scratch storage of the RK3 scheme: the stage workspace and the conserved variables of a stage.
///
struct Rk3Workspace final : StageWorkspace {
  nix::Array4D<float64> work_conserved; ///< conserved variables of an RK3 stage

  void allocate(const HybridChunk& chunk)
  {
    StageWorkspace::allocate(chunk);
    const auto& shape = work_fluid.shape();
    work_conserved.resize({shape[0], shape[1], shape[2], num_conserved_components});
    work_conserved.fill(0);
  }
};

/// zero-filled stage workspace sized for a chunk
inline std::unique_ptr<StageWorkspace> make_stage_workspace(const HybridChunk& chunk)
{
  auto workspace = std::make_unique<StageWorkspace>();
  workspace->allocate(chunk);
  return workspace;
}

/// zero-filled RK3 workspace sized for a chunk
inline std::unique_ptr<Rk3Workspace> make_rk3_workspace(const HybridChunk& chunk)
{
  auto workspace = std::make_unique<Rk3Workspace>();
  workspace->allocate(chunk);
  return workspace;
}

/// charge-to-mass ratios of the kinetic species
inline std::vector<float64> kinetic_charge_to_mass(const ParticleVec& particles)
{
  std::vector<float64> result;
  result.reserve(particles.size());
  for (const auto& particle : particles) {
    result.push_back(particle->q / particle->m);
  }
  return result;
}
} // namespace hybrid

#endif
