// -*- C++ -*-
#ifndef _HYBRID_APPLICATION_HPP_
#define _HYBRID_APPLICATION_HPP_

#include "hybrid.hpp"
#include "hybrid_model.hpp"
#include "hybrid_profile.hpp"
#include "ohm/hybrid_ohm.hpp"
#include "scheme/scheme.hpp"
#include "scheme/services.hpp"

#include "nix/application.hpp"
#include "nix/chunk.hpp"
#include "nix/diag.hpp"

#include <array>
#include <initializer_list>
#include <memory>
#include <ostream>
#include <vector>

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

  /// number of kinetic species the example sets up, from the configuration parameters; it becomes
  /// `Ns`, which the configuration may then leave out or must set to the same value. A negative
  /// value (the default) reads `Ns` from the configuration.
  virtual int get_species_count(const nix::json& parameter);

  /// electromagnetic field eb [index.size(), 6] at the particles index of a species of a chunk, for
  /// the tracker (see Scheme::get_particle_field)
  virtual void gather_field(HybridChunk& chunk, int species, const std::vector<int>& index,
                            float64* eb);
};

class HybridApplication : public nix::Application, public SchemeServices
{
public:
  using base_type  = nix::Application;
  using MpiCommVec = nix::FixedArray4D<MPI_Comm, NumBoundaryModes, 3, 3, 3>;

  HybridApplication(int argc, char** argv, PtrInterface interface);

  ~HybridApplication() override = default;

  int get_num_species() const;

  void gather_field(HybridChunk& chunk, int species, const std::vector<int>& index, float64* eb);

protected:
  MpiCommVec                        mpicommvec;
  bool                              communicators_initialized = false;
  Model                             model_;
  std::unique_ptr<Scheme>           scheme_; ///< time integration of the model
  OhmSolverConfig                   ohm_config_;
  std::unique_ptr<elliptic::Solver> ohm_solver_; ///< Ohm's law solver (a HybridOhm)
  float64                           cfl_limit_ = 1.0;
  bool                              ohm_log_   = false; ///< write the Ohm solver history per step
  StageProfile                      profile_;           ///< wall-clock time of the push stages
  nix::PerformanceSchedule          performance_;       ///< steps with times of every process
  bool                              performance_full_ = false; ///< also list every process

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

  /// the Ohm's law solver of the configuration, for the grid of the chunks
  void create_ohm_solver();

  /// attach a zero-filled workspace to every chunk without one: after setup or a restart, and
  /// to the chunks received in a rebalance
  void attach_workspaces();

  void restore_accepted_halos();

  /// std::invalid_argument if delt is too large for the explicit resistive term
  void check_resistive_time_step() const;

  /// entropy of the electron fluid from the initial state of the chunks
  void initialize_electron_entropy();

  //
  // SchemeServices
  //

  ChunkRange chunks() override;

  bool single_chunk() const override;

  bool is_root() const override;

  void exchange_halo(std::initializer_list<HaloRequest> requests) override;

  void migrate_particles() override;

  void allreduce_sum(float64* values, int count) override;

  int64 allreduce_sum(int64 value) override;

  void allreduce_max(float64* values, int count) override;

  elliptic::Solver& ohm_solver() override;

  StageProfile& profile() override;

  void stage_completed(const char* name) override;

  bool is_push_needed() override;

  /// called after each field and fluid advance of a step with the name of the stage (a hook for
  /// tests; the default does nothing)
  virtual void field_stage_completed(const char* stage);

  PushParameters make_push_parameters();

  void push() override;
};
} // namespace hybrid

#endif
