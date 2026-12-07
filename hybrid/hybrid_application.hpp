// -*- C++ -*-
#ifndef _HYBRID_APPLICATION_HPP_
#define _HYBRID_APPLICATION_HPP_

#include "hybrid.hpp"

#include "engine/field.hpp"
#include "engine/fluid.hpp"
#include "engine/ohm_solver.hpp"
#include "engine/pcc2.hpp"
#include "engine/phasespeed.hpp"
#include "engine/ssor2.hpp"
#include "nix/application.hpp"
#include "nix/chunk.hpp"
#include "nix/diag.hpp"

#include <array>
#include <initializer_list>
#include <ostream>

namespace hybrid
{
class HybridApplicationInterface : public nix::Application::Interface
{
public:
  PtrChunk create_chunk(nix::Dims3D dims, nix::Bool3D has_dim, int id) override;

  virtual int get_num_species();
};

class HybridApplication : public nix::Application
{
public:
  using base_type  = nix::Application;
  using MpiCommVec = nix::FixedArray4D<MPI_Comm, NumBoundaryModes, 3, 3, 3>;

  HybridApplication(int argc, char** argv, PtrInterface interface);

  ~HybridApplication() override = default;

  int get_num_species() const;

protected:
  /// parameters of a time step, shared by all chunks
  struct PushParameters {
    nix::float64                  delt;
    engine::PhaseSpeedParameters  phase;
    engine::FluidParameters       fluid;
    engine::GridSpacing           grid_spacing;
    engine::FluxSpacing           flux_spacing;
    engine::OhmSolverCoefficients ssor2_coefficients;
    engine::Ssor2Config           ssor2_config;
  };

  MpiCommVec mpicommvec;
  bool       communicators_initialized = false;
  int        num_species_              = 0;

  void initialize(int argc, char** argv) override;

  void initialize_diagnostic() override;

  void finalize() override;

  void setup_chunks() override;

  bool rebalance() override;

  void set_chunk_communicators();

  void restore_accepted_halos();

  /// exchange the halos of the given targets on all chunks (their modes must differ)
  void exchange_halo(std::initializer_list<HaloTarget> targets);

  void migrate_particles();

  void update_kinetic_moments();

  void require_kinetic_particles() const;

  bool is_push_needed() override;

  virtual void pcc2_stage_completed(engine::Pcc2Stage stage);

  PushParameters make_push_parameters();

  /// maximum phase speeds at cells and faces from the accepted state
  void compute_phase_speed(const PushParameters& param);

  /// advance the magnetic field and the fluid from the accepted to the work state
  void advance_field_fluid(const PushParameters& param);

  /// solve Ohm's law for the electric field of the work state
  void solve_ohm(const PushParameters& param, int stage_index, std::ostream& log);

  /// average the work state with the accepted state
  void average_work_state();

  /// push particles with the work field and deposit their moments
  void advance_particles(const PushParameters& param, bool rollback);

  /// second-order predictor-corrector-corrector step (Kunz et al., J. Comput. Phys., 2014)
  void push_pcc2(const PushParameters& param, std::ostream& log);

  void push() override;
};
} // namespace hybrid

#endif
