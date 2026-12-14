// -*- C++ -*-
#ifndef _HYBRID_CHUNK_HPP_
#define _HYBRID_CHUNK_HPP_

#include "hybrid.hpp"
#include "hybrid_workspace.hpp"

#include "engine/fluid_primitives.hpp"
#include "engine/mc2.hpp"
#include "engine/ohm_bridge.hpp"
#include "engine/phasespeed.hpp"
#include "engine/rk3.hpp"

#include "nix/array_types.hpp"
#include "nix/chunk.hpp"
#include "nix/xtensor/xtensor_particle.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <variant>
#include <vector>

namespace hybrid
{
/// physical-boundary rule of a halo request (see HybridChunk::set_mirror_boundary)
enum class MirrorPolicy {
  Cell,              ///< every component is mirrored about the boundary face
  StaggeredMagnetic, ///< magnetic components of a staggered field; the normal one about its face
  None,              ///< left alone (edge electric field, accumulated moments)
};

///
/// An array whose halo is exchanged, with its BoundaryMode and its physical-boundary rule.
/// Requests are built by the HybridChunk::halo_*() factories. Requests sharing a BoundaryMode use
/// the same buffer and must not be exchanged at the same time.
///
struct HaloRequest {
  using Accessor4D = nix::Array4D<float64>& (*)(HybridChunk&);
  using Accessor5D = nix::Array5D<float64>& (*)(HybridChunk&);

  const char*                          name;   ///< tells the arrays apart (e.g. "fluid")
  BoundaryMode                         mode;   ///< exchange mode and buffer
  std::variant<Accessor4D, Accessor5D> array;  ///< the array of a chunk
  MirrorPolicy                         mirror; ///< rule at a non-periodic domain boundary
};

class HybridChunk : public nix::Chunk
{
public:
  struct DataContainer;
  struct StateView;
  using base_type    = nix::Chunk;
  using MpiBuffer    = base_type::MpiBuffer;
  using MpiBufferPtr = base_type::MpiBufferPtr;
  using ParticlePtr  = hybrid::ParticlePtr;
  using ParticleVec  = hybrid::ParticleVec;

  struct ParticleDisplacement {
    float64                ratio    = 0;
    int                    species  = -1;
    int                    particle = -1;
    int64_t                id       = 0;
    std::array<float64, 3> before   = {};
    std::array<float64, 3> after    = {};
  };

  struct DataContainer {
    int&                   boundary_margin;
    int&                   Lbx;
    int&                   Ubx;
    int&                   Lby;
    int&                   Uby;
    int&                   Lbz;
    int&                   Ubz;
    int&                   order;
    int&                   num_species;
    float64&               light_speed;
    float64&               adiabatic_index;
    float64&               electron_entropy;
    std::vector<float64>&  load;
    nix::json&             option;
    nix::Array4D<float64>& fluid;
    nix::Array4D<float64>& field_cell;
    nix::Array4D<float64>& field_staggered;
    nix::Array5D<float64>& moment_kinetic;
    nix::Array4D<float64>& current_kinetic;
    ParticleVec&           particles;
    nix::Array5D<float64>& phase_cell;
    nix::Array4D<float64>& curl_b;
    nix::Array4D<float64>& work_fluid;
    nix::Array4D<float64>& work_field_cell;
    nix::Array4D<float64>& work_field_staggered;
    nix::Array3D<float64>& filter_scratch;
    nix::Array4D<float64>& work_conserved;
    engine::Mc2Solver&     mc2;
    engine::OhmSystem&     ohm;
  };

  ///
  /// Accepted state of a chunk and its geometry: what the diagnostics, the model checks and the
  /// output packers read. The work arrays of the time integration are not part of it.
  ///
  struct StateView {
    int                    boundary_margin;
    int                    Lbx;
    int                    Ubx;
    int                    Lby;
    int                    Uby;
    int                    Lbz;
    int                    Ubz;
    int                    order;
    int                    num_species;
    float64                light_speed;
    float64                adiabatic_index;
    float64                electron_entropy;
    nix::Array4D<float64>& fluid;
    nix::Array4D<float64>& field_cell;
    nix::Array4D<float64>& field_staggered;
    nix::Array5D<float64>& moment_kinetic;
    nix::Array4D<float64>& current_kinetic;
    ParticleVec&           particles;
  };

protected:
  int     order;
  int     num_species;
  float64 light_speed;
  float64 adiabatic_index;
  float64 electron_entropy; ///< constant p/rho^gamma of the adiabatic electron fluid

  nix::Array4D<float64> fluid;
  nix::Array4D<float64> field_cell;
  nix::Array4D<float64> field_staggered;
  nix::Array5D<float64> moment_kinetic;
  nix::Array4D<float64> current_kinetic;
  ParticleVec           particles;

  std::unique_ptr<Workspace> workspace_; ///< scratch of the time integration (not serialized)

  /// the attached workspace; std::logic_error without one or with another type
  HybridWorkspace& work();

  const HybridWorkspace& work() const
  {
    return const_cast<HybridChunk*>(this)->work();
  }

  /// copy the interior layer to the ghost layers along each dimension without extent
  template <typename Array>
  void fill_inactive_halo(Array& array);

  /// whether the chunk touches a non-periodic domain boundary (dir: 0 = z, 1 = y, 2 = x;
  /// side: -1 = lower, +1 = upper)
  bool is_physical_boundary(int dir, int side) const;

  /// interior cells of the chunk
  CellRange cell_range() const
  {
    return {Lbz, Ubz, Lby, Uby, Lbx, Ubx};
  }

  /// neighbor offset along z, y, x: 1, or 0 along a dimension without extent, whose ghost
  /// layers hold copies of the interior layer
  std::array<int, 3> get_stride() const
  {
    return {has_zdim() ? 1 : 0, has_ydim() ? 1 : 0, has_xdim() ? 1 : 0};
  }

  /// mirror boundary (legacy SymmetricBoundary) for the array of a halo request at every
  /// non-periodic domain boundary of the chunk, following its MirrorPolicy
  void set_mirror_boundary(const HaloRequest& request);

public:
  HybridChunk(Dims3D dims, Bool3D has_dim, int id = 0);

  ~HybridChunk() override = default;

  // movable but not copyable: the workspace is owned by the chunk
  HybridChunk(HybridChunk&&)            = default;
  HybridChunk& operator=(HybridChunk&&) = default;

  /// accepted state and work arrays; requires a workspace
  DataContainer get_internal_data();

  /// accepted state and geometry of the chunk, without the work arrays of the time integration
  StateView state();

  int get_order() const;

  int get_num_species() const;

  float64 get_electron_entropy() const;

  int64_t get_size_byte() const override;

  int pack(void* buffer, int address) override;

  int unpack(void* buffer, int address) override;

  /// allocate the accepted state (zero-filled); the workspace is attached separately
  void allocate();

  /// attach the scratch storage of the time integration, replacing any previous one
  void set_workspace(std::unique_ptr<Workspace> workspace);

  bool has_workspace() const;

  /// a zero-filled HybridWorkspace sized for this chunk
  std::unique_ptr<HybridWorkspace> make_workspace() const;

  void allocate_mpi_buffers();

  bool exchanges_idle() const;

  void boundary_pack(nix::Array4D<float64>& array, BoundaryMode mode);

  void boundary_unpack(nix::Array4D<float64>& array, BoundaryMode mode);

  void boundary_begin(nix::Array4D<float64>& array, BoundaryMode mode);

  void boundary_end(nix::Array4D<float64>& array, BoundaryMode mode);

  void boundary_pack(nix::Array5D<float64>& array, BoundaryMode mode);

  void boundary_unpack(nix::Array5D<float64>& array, BoundaryMode mode);

  void boundary_begin(nix::Array5D<float64>& array, BoundaryMode mode);

  void boundary_end(nix::Array5D<float64>& array, BoundaryMode mode);

  void particle_boundary_pack();

  void particle_boundary_unpack();

  void particle_boundary_begin();

  void particle_boundary_end();

  bool particle_boundary_probe(bool wait = true);

  void halo_pack(const HaloRequest& request);

  void halo_begin(const HaloRequest& request);

  void halo_end(const HaloRequest& request);

  /// unpack, then the physical boundary and, except after an accumulation, the copies along the
  /// dimensions without extent
  void halo_unpack(const HaloRequest& request);

  /// physical boundary condition for the array of a halo request, applied after its exchange;
  /// the default does nothing (periodic domain)
  virtual void set_boundary_halo(const HaloRequest& request);

  //
  // Halo requests of the chunk arrays
  //

  static HaloRequest halo_fluid();                ///< fluid (BoundaryCopy10)
  static HaloRequest halo_field_cell();           ///< field_cell (BoundaryCopy6)
  static HaloRequest halo_field_staggered();      ///< field_staggered (BoundaryCopy6)
  static HaloRequest halo_moment();               ///< moment_kinetic (BoundaryMomentCopy)
  static HaloRequest halo_moment_accum();         ///< moment_kinetic (BoundaryMomentAccum)
  static HaloRequest halo_phase_cell();           ///< phase_cell (BoundaryCopy9)
  static HaloRequest halo_edge_electric();        ///< Mc2Solver::edge_electric (BoundaryCopy6)
  static HaloRequest halo_ohm_moment();           ///< OhmSystem::moment (BoundaryCopy10)
  static HaloRequest halo_work_fluid();           ///< work_fluid (BoundaryCopy10)
  static HaloRequest halo_work_field_cell();      ///< work_field_cell (BoundaryCopy6)
  static HaloRequest halo_work_field_staggered(); ///< work_field_staggered (BoundaryCopy6)

  //
  // Time integration kernels. They work on this chunk only; the application exchanges halos
  // between them.
  //

  /// copy the accepted state (fluid, field_cell, field_staggered) to the work arrays
  void copy_state_to_work();

  /// copy the work arrays back to the accepted state
  void commit_work_to_state();

  /// maximum phase speeds at cell centers from the accepted state
  void compute_phase_speed_cell(const engine::PhaseSpeedParameters& parameters);

  /// maximum phase speeds at faces from the cell values (needs the phase_cell halo)
  void compute_phase_speed_face();

  /// maximum Courant number delt * v / min(delx, dely, delz) over the cells (needs phase_cell)
  float64 get_max_courant_number(float64 delt) const;

  /// MC2 fluid fluxes at faces and HLL electric fields at edges from the work state
  void compute_mc2_flux(float64 delt, const engine::FluidParameters& parameters);

  /// constrained-transport update of the staggered magnetic field (needs the edge electric halo)
  void advance_magnetic(float64 delt, const engine::GridSpacing& spacing);

  /// interpolate the staggered magnetic field to cell centers (needs its halo)
  void magnetic_face_to_cell();

  /// advance the fluid from the accepted state with the MC2 fluxes
  void advance_fluid(float64 delt, const engine::FluidParameters& parameters,
                     const engine::GridSpacing& spacing, const engine::FluxSpacing& flux_spacing);

  /// RK3 stage of the constrained-transport update of the staggered magnetic field (needs the
  /// edge electric halo)
  void advance_magnetic_rk3(float64 delt, const engine::GridSpacing& spacing,
                            const engine::Rk3Coefficients& coefficients);

  /// RK3 stage of the conservative fluid update into work_conserved; it uses the cell-centered
  /// field of the stage, so it must run before magnetic_face_to_cell()
  void advance_conserved_rk3(float64 delt, const engine::Rk3Coefficients& coefficients,
                             const engine::FluidParameters& parameters,
                             const engine::FluxSpacing&     flux_spacing);

  /// primitive variables of the work state from work_conserved (needs the work_field_cell
  /// magnetic field one cell into the halo)
  void recover_primitive(const engine::FluidParameters& parameters,
                         const engine::GridSpacing&     spacing);

  /// fluid and kinetic moments entering Ohm's law
  void compute_ohm_moment(float64 ion_charge_to_mass, float64 electron_charge_to_mass);

  /// source term of Ohm's law (needs the Ohm moment halo)
  void compute_ohm_source(const engine::GridSpacing& spacing);

  /// one pass of the electric field filter (needs the work_field_cell halo)
  void filter_electric();

  /// average the work state with the accepted state
  void average_work_state();

  /// push particles with the work electromagnetic field
  void push_particle(float64 delt);

  /// restore particles to their positions and velocities before the push
  void rollback_particle();

  /// deposit kinetic moments
  void deposit_moment();

  /// add the periodic halo of the kinetic moments in place (single chunk on a single rank)
  void append_periodic_moment();

  /// one pass of the kinetic moment filter (needs the moment_kinetic halo)
  void filter_moment();

  /// kinetic charge and current densities from the moments
  void compute_current();

  ParticleDisplacement get_max_particle_displacement() const;

  void prepare_particle_migration();

  void reset_load() override;

  void setup(nix::json& config) override;
};
} // namespace hybrid

#endif
