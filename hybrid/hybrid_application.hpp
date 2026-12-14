// -*- C++ -*-
#ifndef _HYBRID_APPLICATION_HPP_
#define _HYBRID_APPLICATION_HPP_

#include "hybrid.hpp"
#include "hybrid_model.hpp"
#include "hybrid_profile.hpp"

#include "engine/fluid_primitives.hpp"
#include "engine/mc2.hpp"
#include "engine/ohm_solver.hpp"
#include "engine/phasespeed.hpp"
#include "engine/rk3.hpp"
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
  PtrChunk create_chunk(Dims3D dims, Bool3D has_dim, int id) override;

  virtual int get_num_species();

  /// length of a fixed domain along its longest direction, from the configuration parameters;
  /// a positive value makes the grid spacing delh = length / max(Nx, Ny, Nz), which the
  /// configuration must then not set. Zero (the default) reads delh from the configuration.
  virtual float64 get_domain_length(const nix::json& parameter);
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
  /// time integration scheme
  enum class Integrator {
    Pcc2, ///< predictor-corrector-corrector for kinetic ions (hybrid)
    Rk3,  ///< TVD third-order Runge-Kutta for fluid ions (quasi-neutral two-fluid)
  };

  /// parameters of a time step, shared by all chunks
  struct PushParameters {
    float64                       delt;
    engine::PhaseSpeedParameters  phase;
    engine::FluidParameters       fluid;
    engine::GridSpacing           grid_spacing;
    engine::FluxSpacing           flux_spacing;
    engine::OhmSolverCoefficients ssor2_coefficients;
    engine::Ssor2Config           ssor2_config;
  };

  MpiCommVec          mpicommvec;
  bool                communicators_initialized = false;
  Model               model_;
  Integrator          integrator_       = Integrator::Pcc2;
  engine::Ssor2Config ohm_config_       = {100, 1.0e-5};
  float64             cfl_limit_        = 1.0;
  bool                ohm_log_          = false; ///< write the SSOR2 history per step
  float64             electron_entropy_ = 0;
  StageProfile        profile_; ///< wall-clock time of the push stages

  void initialize(int argc, char** argv) override;

  std::unique_ptr<nix::CfgParser> create_cfgparser() override;

  void initialize_diagnostic() override;

  void finalize() override;

  void setup_chunks() override;

  bool rebalance() override;

  void set_chunk_communicators();

  /// check the parameters of the chunks (set up or restored) against the model
  void check_chunk_model() const;

  /// decide whether the ion fluid of a hybrid model carries charge, from its density in the
  /// accepted state: exactly zero everywhere gives standard hybrid
  void infer_ion_fluid();

  /// read the time integration parameters and check them against the chunks
  void read_push_configuration();

  /// attach a zero-filled workspace to every chunk without one: after setup or a restart, and
  /// to the chunks received in a rebalance
  void attach_workspaces();

  void restore_accepted_halos();

  /// exchange the halos of the given targets on all chunks (their modes must differ)
  void exchange_halo(std::initializer_list<HaloRequest> requests);

  void migrate_particles();

  void update_kinetic_moments();

  void require_kinetic_particles() const;

  bool is_push_needed() override;

  /// called after each field and fluid advance of a step with the name of the stage (a hook for
  /// tests; the default does nothing)
  virtual void field_stage_completed(const char* stage);

  PushParameters make_push_parameters();

  /// maximum phase speeds at cells and faces from the accepted state
  void compute_phase_speed(const PushParameters& param);

  /// abort if the time step exceeds the CFL limit of the phase speeds
  void check_courant_number(const PushParameters& param);

  /// advance the magnetic field and the fluid from the accepted to the work state
  void advance_field_fluid(const PushParameters& param);

  /// solve Ohm's law for the electric field of the work state, then filter it
  void solve_ohm(const PushParameters& param, int stage_index, int filter_passes,
                 std::ostream& log);

  /// average the work state with the accepted state
  void average_work_state();

  /// push particles with the work field and deposit their moments
  void advance_particles(const PushParameters& param, bool rollback);

  /// second-order predictor-corrector-corrector step (Kunz et al., J. Comput. Phys., 2014)
  void push_pcc2(const PushParameters& param, std::ostream& log);

  /// one RK3 stage of the magnetic field and the fluid in the work state
  void advance_field_fluid_rk3(const PushParameters&          param,
                               const engine::Rk3Coefficients& coefficients);

  /// third-order TVD Runge-Kutta step for the quasi-neutral two-fluid model
  void push_rk3(const PushParameters& param, std::ostream& log);

  void push() override;
};
} // namespace hybrid

#endif
