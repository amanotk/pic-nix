// -*- C++ -*-
#include "hybrid_application.hpp"
#include "hybrid_cfgparser.hpp"

#include "hybrid_chunk.hpp"
#include "hybrid_diag.hpp"

#include "diag/field.hpp"
#include "diag/fluid.hpp"
#include "diag/history.hpp"
#include "diag/hybrid_diag.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace hybrid
{
nix::Application::PtrChunk HybridApplicationInterface::create_chunk(Dims3D dims, Bool3D has_dim,
                                                                    int id)
{
  return std::make_unique<HybridChunk>(dims, has_dim, id);
}

int HybridApplicationInterface::get_num_species()
{
  return static_cast<HybridApplication*>(app_pointer)->get_num_species();
}

float64 HybridApplicationInterface::get_domain_length(const nix::json&)
{
  return 0;
}

int HybridApplication::get_num_species() const
{
  return model_.num_kinetic_species;
}

std::unique_ptr<nix::CfgParser> HybridApplication::create_cfgparser()
{
  auto interface = std::static_pointer_cast<HybridApplicationInterface>(get_interface());
  return std::make_unique<HybridCfgParser>([interface](const nix::json& parameter) {
    return interface != nullptr ? interface->get_domain_length(parameter) : 0.0;
  });
}

HybridApplication::HybridApplication(int argc, char** argv, PtrInterface interface)
    : base_type(argc, argv, std::move(interface))
{
}

void HybridApplication::initialize(int argc, char** argv)
{
  base_type::initialize(argc, argv);
  for (int mode = 0; mode < NumBoundaryModes; ++mode) {
    for (int iz = 0; iz < 3; ++iz) {
      for (int iy = 0; iy < 3; ++iy) {
        for (int ix = 0; ix < 3; ++ix) {
          MPI_Comm_dup(MPI_COMM_WORLD, &mpicommvec(mode, iz, iy, ix));
        }
      }
    }
  }
  communicators_initialized = true;
}

void HybridApplication::finalize()
{
  if (communicators_initialized) {
    for (int mode = 0; mode < NumBoundaryModes; ++mode) {
      for (int iz = 0; iz < 3; ++iz) {
        for (int iy = 0; iy < 3; ++iy) {
          for (int ix = 0; ix < 3; ++ix) {
            MPI_Comm_free(&mpicommvec(mode, iz, iy, ix));
          }
        }
      }
    }
    communicators_initialized = false;
  }
  base_type::finalize();
}

void HybridApplication::set_chunk_communicators()
{
  for (auto& chunk_ptr : chunkvec) {
    auto& chunk = static_cast<HybridChunk&>(*chunk_ptr);
    for (int mode = 0; mode < NumBoundaryModes; ++mode) {
      for (int iz = 0; iz < 3; ++iz) {
        for (int iy = 0; iy < 3; ++iy) {
          for (int ix = 0; ix < 3; ++ix) {
            chunk.set_mpi_communicator(mode, iz, iy, ix, mpicommvec(mode, iz, iy, ix));
          }
        }
      }
    }
  }
}

void HybridApplication::initialize_diagnostic()
{
  base_type::initialize_diagnostic();

  auto interface = std::static_pointer_cast<HybridApplicationInterface>(get_interface());
  diagvec.push_back(std::make_unique<HistoryDiag>(interface));
  diagvec.push_back(std::make_unique<FieldDiag>(interface));
  diagvec.push_back(std::make_unique<FluidDiag>(interface));
}

void HybridApplication::exchange_halo(std::initializer_list<HaloRequest> requests)
{
  StageProfile::Scope scope(profile_, "halo");
  {
    std::array<bool, NumBoundaryModes> used = {};
    for (const auto& request : requests) {
      assert_mpi(used[request.mode] == false,
                 "halo requests of one exchange must use distinct modes");
      used[request.mode] = true;
    }
  }

  // pack-all -> begin-all -> end-all -> unpack-all, as rank-local exchanges require
  for (auto& chunk_ptr : chunkvec) {
    auto& chunk = static_cast<HybridChunk&>(*chunk_ptr);
    for (const auto& request : requests) {
      chunk.halo_pack(request);
    }
    for (const auto& request : requests) {
      chunk.halo_begin(request);
    }
  }
  for (auto& chunk_ptr : chunkvec) {
    auto& chunk = static_cast<HybridChunk&>(*chunk_ptr);
    for (const auto& request : requests) {
      chunk.halo_end(request);
    }
    for (const auto& request : requests) {
      chunk.halo_unpack(request);
    }
  }
}

void HybridApplication::restore_accepted_halos()
{
  exchange_halo({HybridChunk::halo_fluid()});
  exchange_halo({HybridChunk::halo_field_cell()});
  exchange_halo({HybridChunk::halo_field_staggered()});
  if (model_.num_kinetic_species > 0) {
    exchange_halo({HybridChunk::halo_moment()});
  }
}

void HybridApplication::setup_chunks()
{
  base_type::setup_chunks();
  model_ = make_model(cfgparser->get_parameter());
  check_chunk_model();
  read_push_configuration();
  attach_workspaces();
  set_chunk_communicators();
  restore_accepted_halos();
  infer_ion_fluid();
  // moments of the initial particles, so that the initial output includes them; the push
  // deposits them again before use, and a restart keeps the loaded moments
  if (argparser->get_load() == "") {
    update_kinetic_moments();
  }
}

void HybridApplication::attach_workspaces()
{
  for (auto& chunk_ptr : chunkvec) {
    auto& chunk = static_cast<HybridChunk&>(*chunk_ptr);
    if (!chunk.has_workspace()) {
      chunk.set_workspace(chunk.make_workspace());
    }
  }
}

void HybridApplication::read_push_configuration()
{
  auto parameter = cfgparser->get_parameter();

  // integrator of the model (normalize_parameters checks a given `integrator` against it)
  integrator_ = model_.kind == ModelKind::Qntf ? Integrator::Rk3 : Integrator::Pcc2;

  // Ohm's law solver and CFL limit
  ohm_config_.max_iterations = parameter.value("ohm_max_iterations", 100);
  ohm_config_.tolerance      = parameter.value("ohm_tolerance", 1.0e-5);
  cfl_limit_                 = parameter.value("cfl_max", 1.0);
  ohm_log_                   = parameter.value("ohm_log", false);
  if (ohm_config_.max_iterations <= 0) {
    throw std::invalid_argument("Hybrid ohm_max_iterations must be positive");
  }
  if (!std::isfinite(ohm_config_.tolerance) || ohm_config_.tolerance <= 0) {
    throw std::invalid_argument("Hybrid ohm_tolerance must be positive and finite");
  }
  if (parameter.contains("cfl")) {
    throw std::invalid_argument("Hybrid `cfl` is renamed to `cfl_max` (the largest allowed "
                                "Courant number)");
  }
  if (!std::isfinite(cfl_limit_) || cfl_limit_ <= 0) {
    throw std::invalid_argument("Hybrid cfl_max must be positive and finite");
  }

  // the electron entropy is a constant of the run and must agree on all chunks
  // entropy = {min(value), -max(value)} over all chunks
  float64 entropy[2] = {std::numeric_limits<float64>::max(), std::numeric_limits<float64>::max()};
  for (const auto& chunk_ptr : chunkvec) {
    const auto value = static_cast<const HybridChunk&>(*chunk_ptr).get_electron_entropy();
    entropy[0]       = std::min(entropy[0], value);
    entropy[1]       = std::min(entropy[1], -value);
  }
  MPI_Allreduce(MPI_IN_PLACE, entropy, 2, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  if (entropy[0] != -entropy[1] || !std::isfinite(entropy[0]) || entropy[0] < 0) {
    throw std::invalid_argument("Hybrid electron entropy must be the same nonnegative finite "
                                "value on all chunks");
  }
  electron_entropy_ = entropy[0];
}

void HybridApplication::check_chunk_model() const
{
  // the chunks set up by the example or restored from a checkpoint must agree with the model
  const int num_species = model_.num_kinetic_species;
  for (const auto& chunk_ptr : chunkvec) {
    auto data = static_cast<HybridChunk&>(*chunk_ptr).state();
    if (data.num_species != num_species) {
      throw std::invalid_argument(
          fmt::format("Hybrid chunk {} has {} kinetic species, but the configuration sets Ns = {}",
                      chunk_ptr->get_id(), data.num_species, num_species));
    }
    if (data.light_speed != model_.units.cc || data.adiabatic_index != model_.units.gamma) {
      throw std::invalid_argument(
          fmt::format("Hybrid chunk {} has cc = {} and gamma = {}, but the configuration sets cc "
                      "= {} and gamma = {}",
                      chunk_ptr->get_id(), data.light_speed, data.adiabatic_index, model_.units.cc,
                      model_.units.gamma));
    }
    for (int species = 0; species < num_species; ++species) {
      const auto& particle = *data.particles[species];
      if (!std::isfinite(particle.m) || particle.m <= 0 || !std::isfinite(particle.q)) {
        throw std::invalid_argument(fmt::format(
            "Hybrid kinetic species {} of chunk {} needs a positive finite mass and a finite "
            "charge: q = {}, m = {}",
            species, chunk_ptr->get_id(), particle.q, particle.m));
      }
    }
  }

  // each species has the same charge-to-mass ratio on all chunks:
  // ratio = {min(q/m), -max(q/m)} per species over all chunks
  std::vector<float64> ratio(2 * num_species, std::numeric_limits<float64>::max());
  for (const auto& chunk_ptr : chunkvec) {
    auto data = static_cast<HybridChunk&>(*chunk_ptr).state();
    for (int species = 0; species < num_species; ++species) {
      const auto&   particle = *data.particles[species];
      const float64 value    = particle.q / particle.m;
      ratio[2 * species + 0] = std::min(ratio[2 * species + 0], value);
      ratio[2 * species + 1] = std::min(ratio[2 * species + 1], -value);
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, ratio.data(), static_cast<int>(ratio.size()), MPI_DOUBLE, MPI_MIN,
                MPI_COMM_WORLD);
  for (int species = 0; species < num_species; ++species) {
    if (ratio[2 * species + 0] != -ratio[2 * species + 1]) {
      throw std::invalid_argument(fmt::format(
          "Hybrid kinetic species {} must have the same charge-to-mass ratio on all chunks",
          species));
    }
  }
}

void HybridApplication::infer_ion_fluid()
{
  if (model_.kind == ModelKind::Hybrid) {
    // largest ion fluid density in the interior cells of all chunks
    float64 density = 0;
    for (const auto& chunk_ptr : chunkvec) {
      auto  data  = static_cast<HybridChunk&>(*chunk_ptr).state();
      auto& fluid = data.fluid;
      for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
        for (int iy = data.Lby; iy <= data.Uby; ++iy) {
          for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
            const float64 value = std::abs(fluid(iz, iy, ix, fluid_component::ion_density));
            density             = std::isfinite(value) ? std::max(density, value)
                                                       : std::numeric_limits<float64>::infinity();
          }
        }
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, &density, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    // a charged ion fluid with kinetic species (generalized hybrid) needs a validated scheme
    model_.ion_fluid = density != 0;
    if (model_.ion_fluid) {
      throw std::invalid_argument(
          "Hybrid model \"hybrid\" with a nonzero ion fluid density (generalized hybrid) is not "
          "supported yet: the example must set the initial ion fluid density to zero");
    }
  }

  json log = {
      {"model", model_name(model_.kind)},
      {"kinetic_species", model_.num_kinetic_species},
      {"ion_fluid", model_.ion_fluid ? "charged" : "uncharged"},
      {"ion_charge_to_mass", model_.units.ion_charge_to_mass()},
      {"electron_charge_to_mass", model_.units.electron_charge_to_mass()},
  };
  logger->append(curstep, "model", log);
}

bool HybridApplication::rebalance()
{
  if (!base_type::rebalance()) {
    return false;
  }
  // chunks received from other ranks come without a workspace
  attach_workspaces();
  set_chunk_communicators();
  restore_accepted_halos();
  return true;
}

void HybridApplication::migrate_particles()
{
  HybridChunk::ParticleDisplacement local;
  for (const auto& chunk_ptr : chunkvec) {
    auto candidate = static_cast<const HybridChunk&>(*chunk_ptr).get_max_particle_displacement();
    if (candidate.ratio > local.ratio) {
      local = candidate;
    }
  }

  struct {
    double ratio;
    int    rank;
  } local_max{local.ratio, thisrank}, global_max{};
  MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);

  static_assert(std::is_trivially_copyable_v<HybridChunk::ParticleDisplacement>);
  HybridChunk::ParticleDisplacement global = local;
  MPI_Bcast(&global, sizeof(global), MPI_BYTE, global_max.rank, MPI_COMM_WORLD);
  assert_mpi(global.ratio <= 1.0,
             fmt::format("particle crossed more than one chunk: ratio={}, species={}, id={}, "
                         "before=({}, {}, {}), after=({}, {}, {})",
                         global.ratio, global.species, global.id, global.before[0],
                         global.before[1], global.before[2], global.after[0], global.after[1],
                         global.after[2]));

  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).prepare_particle_migration();
  }
  for (auto& chunk_ptr : chunkvec) {
    auto& chunk = static_cast<HybridChunk&>(*chunk_ptr);
    chunk.particle_boundary_pack();
    chunk.particle_boundary_begin();
  }
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).particle_boundary_probe(true);
  }
  for (auto& chunk_ptr : chunkvec) {
    auto& chunk = static_cast<HybridChunk&>(*chunk_ptr);
    chunk.particle_boundary_end();
    chunk.particle_boundary_unpack();
    chunk.reset_load();
  }
}

void HybridApplication::update_kinetic_moments()
{
  if (model_.num_kinetic_species == 0) {
    return;
  }
  StageProfile::Scope scope(profile_, "moment");

  if (nprocess == 1 && chunkvec.size() == 1) {
    // legacy periodic accumulation for a single chunk
    auto& chunk = static_cast<HybridChunk&>(*chunkvec.front());
    chunk.deposit_moment();
    chunk.append_periodic_moment();
    for (int pass = 0; pass < 2; ++pass) {
      chunk.filter_moment();
      exchange_halo({HybridChunk::halo_moment()});
    }
    chunk.compute_current();
    return;
  }

  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).deposit_moment();
  }
  exchange_halo({HybridChunk::halo_moment_accum()});
  exchange_halo({HybridChunk::halo_moment()});

  for (int pass = 0; pass < 2; ++pass) {
    for (auto& chunk_ptr : chunkvec) {
      static_cast<HybridChunk&>(*chunk_ptr).filter_moment();
    }
    exchange_halo({HybridChunk::halo_moment()});
  }

  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).compute_current();
  }
}

void HybridApplication::require_kinetic_particles() const
{
  int local_count = 0;
  for (const auto& chunk_ptr : chunkvec) {
    const auto data = static_cast<HybridChunk&>(*chunk_ptr).state();
    for (const auto& particle : data.particles) {
      local_count += particle->Np;
    }
  }
  int global_count = 0;
  MPI_Allreduce(&local_count, &global_count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (global_count == 0) {
    throw std::invalid_argument("Hybrid application push requires kinetic particles");
  }
}

bool HybridApplication::is_push_needed()
{
  return curtime < argparser->get_physical_time_max();
}

void HybridApplication::field_stage_completed(const char*)
{
}

HybridApplication::PushParameters HybridApplication::make_push_parameters()
{
  auto&         first_chunk     = static_cast<HybridChunk&>(*chunkvec.front());
  auto          first_data      = first_chunk.state();
  const float64 light_speed     = first_data.light_speed;
  const float64 adiabatic_index = first_data.adiabatic_index;
  const float64 delx            = first_chunk.get_delx();
  const float64 dely            = first_chunk.get_dely();
  const float64 delz            = first_chunk.get_delz();

  // Charge-to-mass ratios for the unit ion mass density (see Units): qmi = c / lp makes the ion
  // inertial length c / omega_pi = lp (omega_pi^2 = rho qmi^2), and qme = -mie * qmi. Without a
  // charged ion fluid (standard hybrid) qmi = 0, as in the legacy code.
  const float64 qmi = model_.fluid_ion_charge_to_mass();
  const float64 qme = model_.units.electron_charge_to_mass();

  PushParameters param{
      cfgparser->get_delt(),
      {light_speed, adiabatic_index, qmi, qme, delx, dely, delz},
      {light_speed, adiabatic_index, qme, qmi, electron_entropy_},
      {delx, dely, delz},
      {delx, dely, delz},
      engine::compute_ssor2_coefficients(light_speed, delx, dely, delz, first_chunk.has_xdim(),
                                         first_chunk.has_ydim(), first_chunk.has_zdim()),
      ohm_config_,
  };
  return param;
}

void HybridApplication::compute_phase_speed(const PushParameters& param)
{
  StageProfile::Scope scope(profile_, "phase_speed");
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).compute_phase_speed_cell(param.phase);
  }
  exchange_halo({HybridChunk::halo_phase_cell()});
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).compute_phase_speed_face();
  }
}

void HybridApplication::check_courant_number(const PushParameters& param)
{
  float64 courant = 0;
  for (const auto& chunk_ptr : chunkvec) {
    courant = std::max(
        courant, static_cast<const HybridChunk&>(*chunk_ptr).get_max_courant_number(param.delt));
  }
  MPI_Allreduce(MPI_IN_PLACE, &courant, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (!(courant <= cfl_limit_)) {
    throw std::runtime_error(fmt::format("Hybrid time step {} violates the CFL condition at step "
                                         "{}: Courant number {} exceeds cfl_max = {}",
                                         param.delt, curstep, courant, cfl_limit_));
  }
}

void HybridApplication::advance_field_fluid(const PushParameters& param)
{
  StageProfile::Scope scope(profile_, "field_fluid");
  // MC2 fluxes; edge electric values need two ghost cells for the Lb-1 CT update
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).compute_mc2_flux(param.delt, param.fluid);
  }
  exchange_halo({HybridChunk::halo_edge_electric()});

  // magnetic field
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).advance_magnetic(param.delt, param.grid_spacing);
  }
  exchange_halo({HybridChunk::halo_work_field_staggered()});

  // fluid
  for (auto& chunk_ptr : chunkvec) {
    auto& chunk = static_cast<HybridChunk&>(*chunk_ptr);
    chunk.magnetic_face_to_cell();
    chunk.advance_fluid(param.delt, param.fluid, param.grid_spacing, param.flux_spacing);
  }
  exchange_halo({HybridChunk::halo_work_fluid(), HybridChunk::halo_work_field_cell()});
}

void HybridApplication::solve_ohm(const PushParameters& param, int stage_index, int filter_passes,
                                  std::ostream& log)
{
  StageProfile::Scope scope(profile_, "ohm");

  // moments and source term
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr)
        .compute_ohm_moment(param.phase.ion_charge_to_mass, param.phase.electron_charge_to_mass);
  }
  exchange_halo({HybridChunk::halo_ohm_moment()});
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).compute_ohm_source(param.grid_spacing);
  }

  // global SSOR2 solve for the electric field
  engine::OhmSolveContext context = {
      [&](const engine::OhmSystemOperation& operation) {
        for (auto& chunk_ptr : chunkvec) {
          auto                  data   = static_cast<HybridChunk&>(*chunk_ptr).get_internal_data();
          engine::OhmSystemView system = data.ohm.view(data.work_field_cell);
          operation(system);
        }
      },
      [&]() { exchange_halo({HybridChunk::halo_work_field_cell()}); },
      [&](float64 error_sum, float64 norm_sum) {
        StageProfile::Scope reduce_scope(profile_, "ohm_reduce");
        const float64       local_residual[2]  = {error_sum, norm_sum};
        float64             global_residual[2] = {};
        MPI_Allreduce(local_residual, global_residual, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        return std::pair{global_residual[0], global_residual[1]};
      },
      [&](int iteration, const engine::OhmSolveStats& stats) {
        log << "iter=" << iteration << ", error=" << stats.relative_residual << "\n";
      },
  };
  engine::LegacySsor2 solver(param.ssor2_coefficients, param.ssor2_config);
  const auto          stats = solver.solve(context);
  log << "# Ohm stage " << stage_index << ": iterations=" << stats.iterations
      << " converged=" << (stats.converged ? "true" : "false") << "\n";
  if (!stats.converged && thisrank == 0) {
    // as in the legacy code, the last iterate is used
    std::cerr << fmt::format("warning: Hybrid SSOR2 did not converge at step {} Ohm stage {}: "
                             "iterations={}, error={}",
                             curstep, stage_index, stats.iterations, stats.relative_residual)
              << std::endl;
  }

  // final E-field halo after the solve (width 2 per legacy), then the filter passes
  exchange_halo({HybridChunk::halo_work_field_cell()});
  for (int pass = 0; pass < filter_passes; ++pass) {
    for (auto& chunk_ptr : chunkvec) {
      static_cast<HybridChunk&>(*chunk_ptr).filter_electric();
    }
    exchange_halo({HybridChunk::halo_work_field_cell()});
  }
}

void HybridApplication::average_work_state()
{
  StageProfile::Scope scope(profile_, "average");
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).average_work_state();
  }
  exchange_halo({HybridChunk::halo_work_fluid(), HybridChunk::halo_work_field_cell()});
}

void HybridApplication::advance_particles(const PushParameters& param, bool rollback)
{
  // push with the averaged work field
  {
    StageProfile::Scope scope(profile_, "particle_push");
    for (auto& chunk_ptr : chunkvec) {
      static_cast<HybridChunk&>(*chunk_ptr).push_particle(param.delt);
    }
  }

  // deposit before sorting so xv remains the accepted particle snapshot
  update_kinetic_moments();

  if (rollback) {
    for (auto& chunk_ptr : chunkvec) {
      static_cast<HybridChunk&>(*chunk_ptr).rollback_particle();
    }
  } else {
    StageProfile::Scope scope(profile_, "particle_migrate");
    migrate_particles();
  }
}

void HybridApplication::push_pcc2(const PushParameters& param, std::ostream& log)
{
  // predictor
  advance_field_fluid(param);
  field_stage_completed("PredictorField");
  solve_ohm(param, 1, 2, log);
  average_work_state();

  // first corrector: particles are pushed for their moments, then rolled back
  advance_particles(param, true);
  advance_field_fluid(param);
  field_stage_completed("FirstCorrectorField");
  solve_ohm(param, 2, 2, log);
  average_work_state();

  // second corrector: the particle push is final
  advance_particles(param, false);
  advance_field_fluid(param);
  field_stage_completed("SecondCorrectorField");
  solve_ohm(param, 3, 2, log);
}

void HybridApplication::advance_field_fluid_rk3(const PushParameters&          param,
                                                const engine::Rk3Coefficients& coefficients)
{
  StageProfile::Scope scope(profile_, "field_fluid");
  // MC2 fluxes; edge electric values need two ghost cells for the Lb-1 CT update
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).compute_mc2_flux(param.delt, param.fluid);
  }
  exchange_halo({HybridChunk::halo_edge_electric()});

  // magnetic field
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr)
        .advance_magnetic_rk3(param.delt, param.grid_spacing, coefficients);
  }
  exchange_halo({HybridChunk::halo_work_field_staggered()});

  // fluid: the conservative update uses the cell field of the stage, before the new magnetic
  // field is interpolated to the cells
  for (auto& chunk_ptr : chunkvec) {
    auto& chunk = static_cast<HybridChunk&>(*chunk_ptr);
    chunk.advance_conserved_rk3(param.delt, coefficients, param.fluid, param.flux_spacing);
    chunk.magnetic_face_to_cell();
    chunk.recover_primitive(param.fluid, param.grid_spacing);
  }
  exchange_halo({HybridChunk::halo_work_fluid(), HybridChunk::halo_work_field_cell()});
}

void HybridApplication::push_rk3(const PushParameters& param, std::ostream& log)
{
  // legacy RK3::push: each stage solves Ohm's law (no filter) for the state of the stage
  static constexpr const char* rk3_stage_names[] = {"Rk3Stage1", "Rk3Stage2", "Rk3Stage3"};
  for (int stage = 0; stage < static_cast<int>(engine::tvd_rk3_stages.size()); ++stage) {
    solve_ohm(param, stage + 1, 0, log);
    advance_field_fluid_rk3(param, engine::tvd_rk3_stages[stage]);
    field_stage_completed(rk3_stage_names[stage]);
  }
}

void HybridApplication::push()
{
  const float64 wclock1 = nix::wall_clock();
  profile_.reset();

  try {
    StageProfile::Scope scope(profile_, "other");

    PushParameters param = make_push_parameters();
    if (integrator_ == Integrator::Pcc2) {
      require_kinetic_particles();
    }

    // SSOR2 history, only kept if requested
    std::ostringstream ssor_log;
    if (!ohm_log_ || thisrank != 0) {
      ssor_log.setstate(std::ios_base::badbit);
    }

    {
      StageProfile::Scope copy_scope(profile_, "copy");
      for (auto& chunk_ptr : chunkvec) {
        static_cast<HybridChunk&>(*chunk_ptr).copy_state_to_work();
      }
    }

    // moments of the accepted particles; the phase speeds are evaluated once per step and
    // reused by all stages
    update_kinetic_moments();
    compute_phase_speed(param);
    check_courant_number(param);

    switch (integrator_) {
    case Integrator::Pcc2:
      push_pcc2(param, ssor_log);
      break;
    case Integrator::Rk3:
      push_rk3(param, ssor_log);
      break;
    }

    {
      StageProfile::Scope copy_scope(profile_, "copy");
      for (auto& chunk_ptr : chunkvec) {
        static_cast<HybridChunk&>(*chunk_ptr).commit_work_to_state();
      }
    }

    if (ohm_log_ && thisrank == 0) {
      StageProfile::Scope log_scope(profile_, "ohm_log");
      const auto          ssor_dir = std::filesystem::path(get_basedir()) / "ssor";
      std::filesystem::create_directories(ssor_dir);
      auto slog = diag::open_output(ssor_dir / ("step_" + std::to_string(curstep + 1) + ".log"));
      slog << ssor_log.str();
    }
  } catch (const std::exception& e) {
    std::cerr << "Hybrid push() failed: " << e.what() << std::endl;
    throw;
  }

  // wall-clock time of the push and of its stages on this rank
  json log = {{"elapsed", nix::wall_clock() - wclock1}, {"stage", profile_.get_elapsed()}};
  logger->append(curstep, "push", log);
}
} // namespace hybrid
