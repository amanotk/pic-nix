// -*- C++ -*-
#ifndef _HYBRID_CHUNK_HPP_
#define _HYBRID_CHUNK_HPP_

#include "hybrid.hpp"

#include "engine/field.hpp"
#include "engine/fluid.hpp"
#include "engine/phasespeed.hpp"
#include "engine/rk3.hpp"

#include "nix/array_types.hpp"
#include "nix/chunk.hpp"
#include "nix/xtensor/xtensor_particle.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace hybrid
{
class HybridChunk : public nix::Chunk
{
public:
  struct DataContainer;
  using base_type    = nix::Chunk;
  using MpiBuffer    = base_type::MpiBuffer;
  using MpiBufferPtr = base_type::MpiBufferPtr;
  using ParticlePtr  = std::shared_ptr<nix::XtensorParticle>;
  using ParticleVec  = std::vector<ParticlePtr>;

  struct ParticleDisplacement {
    nix::float64                ratio    = 0;
    int                         species  = -1;
    int                         particle = -1;
    int64_t                     id       = 0;
    std::array<nix::float64, 3> before   = {};
    std::array<nix::float64, 3> after    = {};
  };

  struct DataContainer {
    int&                        boundary_margin;
    int&                        Lbx;
    int&                        Ubx;
    int&                        Lby;
    int&                        Uby;
    int&                        Lbz;
    int&                        Ubz;
    int&                        order;
    int&                        num_species;
    nix::float64&               light_speed;
    nix::float64&               adiabatic_index;
    nix::float64&               electron_entropy;
    std::vector<nix::float64>&  load;
    nix::json&                  option;
    nix::Array3D<nix::float64>& eta;
    nix::Array3D<nix::float64>& chi;
    nix::Array4D<nix::float64>& fluid;
    nix::Array4D<nix::float64>& field_cell;
    nix::Array4D<nix::float64>& field_staggered;
    nix::Array5D<nix::float64>& moment_kinetic;
    nix::Array4D<nix::float64>& current_kinetic;
    nix::Array4D<nix::float64>& background_cell;
    nix::Array4D<nix::float64>& background_x_face;
    nix::Array4D<nix::float64>& background_y_face;
    nix::Array4D<nix::float64>& background_z_face;
    ParticleVec&                particles;
    nix::Array5D<nix::float64>& phase_cell;
    nix::Array5D<nix::float64>& phase_face;
    nix::Array4D<nix::float64>& curl_b;
    nix::Array4D<nix::float64>& ohm_moment;
    nix::Array4D<nix::float64>& resistive_field;
    nix::Array5D<nix::float64>& fluid_flux;
    nix::Array4D<nix::float64>& field_flux;
    nix::Array4D<nix::float64>& work_fluid;
    nix::Array4D<nix::float64>& work_field_cell;
    nix::Array4D<nix::float64>& work_field_staggered;
    nix::Array4D<nix::float64>& solver_left;
    nix::Array4D<nix::float64>& solver_right;
    nix::Array4D<nix::float64>& solver_field_x;
    nix::Array4D<nix::float64>& solver_field_y;
    nix::Array4D<nix::float64>& solver_field_z;
    nix::Array4D<nix::float64>& ohm_source;
    nix::Array3D<nix::float64>& filter_scratch;
    nix::Array4D<nix::float64>& work_conserved;
  };

protected:
  int          order;
  int          num_species;
  nix::float64 light_speed;
  nix::float64 adiabatic_index;
  nix::float64 electron_entropy; ///< constant p/rho^gamma of the adiabatic electron fluid

  nix::Array3D<nix::float64> eta;
  nix::Array3D<nix::float64> chi;
  nix::Array4D<nix::float64> fluid;
  nix::Array4D<nix::float64> field_cell;
  nix::Array4D<nix::float64> field_staggered;
  nix::Array5D<nix::float64> moment_kinetic;
  nix::Array4D<nix::float64> current_kinetic;
  nix::Array4D<nix::float64> background_cell;
  nix::Array4D<nix::float64> background_x_face;
  nix::Array4D<nix::float64> background_y_face;
  nix::Array4D<nix::float64> background_z_face;
  ParticleVec                particles;

  nix::Array5D<nix::float64> phase_cell;
  nix::Array5D<nix::float64> phase_face;
  nix::Array4D<nix::float64> curl_b;
  nix::Array4D<nix::float64> ohm_moment;
  nix::Array4D<nix::float64> resistive_field;

  nix::Array5D<nix::float64> fluid_flux;
  nix::Array4D<nix::float64> field_flux;
  nix::Array4D<nix::float64> work_fluid;
  nix::Array4D<nix::float64> work_field_cell;
  nix::Array4D<nix::float64> work_field_staggered;
  nix::Array4D<nix::float64> solver_left;
  nix::Array4D<nix::float64> solver_right;
  nix::Array4D<nix::float64> solver_field_x;
  nix::Array4D<nix::float64> solver_field_y;
  nix::Array4D<nix::float64> solver_field_z;
  nix::Array4D<nix::float64> ohm_source;
  nix::Array3D<nix::float64> filter_scratch;
  nix::Array4D<nix::float64> work_conserved;

  /// copy the interior layer to the ghost layers along each dimension without extent
  template <typename Array>
  void fill_inactive_halo(Array& array);

  /// whether the chunk touches a non-periodic domain boundary (dir: 0 = z, 1 = y, 2 = x;
  /// side: -1 = lower, +1 = upper)
  bool is_physical_boundary(int dir, int side) const;

  /// mirror boundary (legacy SymmetricBoundary) for the array of a halo target at every
  /// non-periodic domain boundary of the chunk
  void set_mirror_boundary(HaloTarget target);

public:
  HybridChunk(nix::Dims3D dims, nix::Bool3D has_dim, int id = 0);

  ~HybridChunk() override = default;

  DataContainer get_internal_data();

  int get_order() const;

  int get_num_species() const;

  nix::float64 get_electron_entropy() const;

  int64_t get_size_byte() const override;

  int pack(void* buffer, int address) override;

  int unpack(void* buffer, int address) override;

  void allocate();

  void allocate_mpi_buffers();

  bool exchanges_idle() const;

  void boundary_pack(nix::Array4D<nix::float64>& array, BoundaryMode mode);

  void boundary_unpack(nix::Array4D<nix::float64>& array, BoundaryMode mode);

  void boundary_begin(nix::Array4D<nix::float64>& array, BoundaryMode mode);

  void boundary_end(nix::Array4D<nix::float64>& array, BoundaryMode mode);

  void boundary_pack(nix::Array5D<nix::float64>& array, BoundaryMode mode);

  void boundary_unpack(nix::Array5D<nix::float64>& array, BoundaryMode mode);

  void boundary_begin(nix::Array5D<nix::float64>& array, BoundaryMode mode);

  void boundary_end(nix::Array5D<nix::float64>& array, BoundaryMode mode);

  void particle_boundary_pack();

  void particle_boundary_unpack();

  void particle_boundary_begin();

  void particle_boundary_end();

  bool particle_boundary_probe(bool wait = true);

  void halo_pack(HaloTarget target);

  void halo_begin(HaloTarget target);

  void halo_end(HaloTarget target);

  void halo_unpack(HaloTarget target);

  /// physical boundary condition for the array of a halo target, applied after its exchange;
  /// the default does nothing (periodic domain)
  virtual void set_boundary_halo(HaloTarget target);

  static BoundaryMode get_halo_mode(HaloTarget target);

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
  nix::float64 get_max_courant_number(nix::float64 delt) const;

  /// MC2 fluid fluxes at faces and HLL electric fields at edges from the work state
  void compute_mc2_flux(nix::float64 delt, const engine::FluidParameters& parameters);

  /// constrained-transport update of the staggered magnetic field (needs the field_flux halo)
  void advance_magnetic(nix::float64 delt, const engine::GridSpacing& spacing);

  /// interpolate the staggered magnetic field to cell centers (needs its halo)
  void magnetic_face_to_cell();

  /// advance the fluid from the accepted state with the MC2 fluxes
  void advance_fluid(nix::float64 delt, const engine::FluidParameters& parameters,
                     const engine::GridSpacing& spacing, const engine::FluxSpacing& flux_spacing);

  /// RK3 stage of the constrained-transport update of the staggered magnetic field (needs the
  /// field_flux halo)
  void advance_magnetic_rk3(nix::float64 delt, const engine::GridSpacing& spacing,
                            const engine::Rk3Coefficients& coefficients);

  /// RK3 stage of the conservative fluid update into work_conserved; it uses the cell-centered
  /// field of the stage, so it must run before magnetic_face_to_cell()
  void advance_conserved_rk3(nix::float64 delt, const engine::Rk3Coefficients& coefficients,
                             const engine::FluidParameters& parameters,
                             const engine::FluxSpacing&     flux_spacing);

  /// primitive variables of the work state from work_conserved (needs the work_field_cell
  /// magnetic field one cell into the halo)
  void recover_primitive(const engine::FluidParameters& parameters,
                         const engine::GridSpacing&     spacing);

  /// fluid and kinetic moments entering Ohm's law
  void compute_ohm_moment(nix::float64 ion_charge_to_mass, nix::float64 electron_charge_to_mass);

  /// source term of Ohm's law (needs the ohm_moment halo)
  void compute_ohm_source(const engine::GridSpacing& spacing);

  /// one pass of the electric field filter (needs the work_field_cell halo)
  void filter_electric();

  /// average the work state with the accepted state
  void average_work_state();

  /// push particles with the work electromagnetic field
  void push_particle(nix::float64 delt);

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
