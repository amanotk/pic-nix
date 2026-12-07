// -*- C++ -*-
#include "hybrid_application.hpp"

#include "hybrid_chunk.hpp"
#include "hybrid_diag.hpp"

#include "diag/field.hpp"
#include "diag/history.hpp"
#include "diag/hybrid_diag.hpp"

#include <array>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace hybrid
{
nix::Application::PtrChunk HybridApplicationInterface::create_chunk(nix::Dims3D dims,
                                                                    nix::Bool3D has_dim, int id)
{
  return std::make_unique<HybridChunk>(dims, has_dim, id);
}

int HybridApplicationInterface::get_num_species()
{
  return static_cast<HybridApplication*>(app_pointer)->get_num_species();
}

int HybridApplication::get_num_species() const
{
  return num_species_;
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
}

void HybridApplication::exchange_halo(std::initializer_list<HaloTarget> targets)
{
  {
    std::array<bool, NumBoundaryModes> used = {};
    for (auto target : targets) {
      auto mode = HybridChunk::get_halo_mode(target);
      assert_mpi(used[mode] == false, "halo targets of one exchange must use distinct modes");
      used[mode] = true;
    }
  }

  // pack-all -> begin-all -> end-all -> unpack-all, as rank-local exchanges require
  for (auto& chunk_ptr : chunkvec) {
    auto& chunk = static_cast<HybridChunk&>(*chunk_ptr);
    for (auto target : targets) {
      chunk.halo_pack(target);
    }
    for (auto target : targets) {
      chunk.halo_begin(target);
    }
  }
  for (auto& chunk_ptr : chunkvec) {
    auto& chunk = static_cast<HybridChunk&>(*chunk_ptr);
    for (auto target : targets) {
      chunk.halo_end(target);
    }
    for (auto target : targets) {
      chunk.halo_unpack(target);
    }
  }
}

void HybridApplication::restore_accepted_halos()
{
  exchange_halo({HaloFluid});
  exchange_halo({HaloFieldCell});
  exchange_halo({HaloFieldStaggered});
  exchange_halo({HaloMoment});
}

void HybridApplication::setup_chunks()
{
  base_type::setup_chunks();
  num_species_ = cfgparser->get_parameter().value("Ns", 0);
  set_chunk_communicators();
  restore_accepted_halos();
}

bool HybridApplication::rebalance()
{
  if (!base_type::rebalance()) {
    return false;
  }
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
  if (nprocess == 1 && chunkvec.size() == 1) {
    // legacy periodic accumulation for a single chunk
    auto& chunk = static_cast<HybridChunk&>(*chunkvec.front());
    chunk.deposit_moment();
    chunk.append_periodic_moment();
    for (int pass = 0; pass < 2; ++pass) {
      chunk.filter_moment();
      exchange_halo({HaloMoment});
    }
    chunk.compute_current();
    return;
  }

  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).deposit_moment();
  }
  exchange_halo({HaloMomentAccum});
  exchange_halo({HaloMoment});

  for (int pass = 0; pass < 2; ++pass) {
    for (auto& chunk_ptr : chunkvec) {
      static_cast<HybridChunk&>(*chunk_ptr).filter_moment();
    }
    exchange_halo({HaloMoment});
  }

  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).compute_current();
  }
}

void HybridApplication::require_kinetic_particles() const
{
  int local_count = 0;
  for (const auto& chunk_ptr : chunkvec) {
    const auto data = static_cast<HybridChunk&>(*chunk_ptr).get_internal_data();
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

void HybridApplication::pcc2_stage_completed(engine::Pcc2Stage)
{
}

HybridApplication::PushParameters HybridApplication::make_push_parameters()
{
  auto&              first_chunk     = static_cast<HybridChunk&>(*chunkvec.front());
  auto               first_data      = first_chunk.get_internal_data();
  const nix::float64 light_speed     = first_data.light_speed;
  const nix::float64 adiabatic_index = first_data.adiabatic_index;
  const nix::float64 delx            = first_chunk.get_delx();
  const nix::float64 dely            = first_chunk.get_dely();
  const nix::float64 delz            = first_chunk.get_delz();

  // Charge-to-mass ratios: legacy beam sets qmi=0 (ion fluid inactive) and
  // qme = qe/me = -cc * mie / sqrt(4*pi).
  const nix::float64 mie = cfgparser->get_parameter().value("mie", 100.0);
  const nix::float64 qme = -light_speed * mie / std::sqrt(nix::math::pi4);

  // TODO: the electron entropy is taken from the first cell of the first local chunk
  const nix::float64 electron_entropy =
      first_data.fluid(first_data.Lbz, first_data.Lby, first_data.Lbx,
                       fluid_component::electron_pressure) /
      std::pow(first_data.fluid(first_data.Lbz, first_data.Lby, first_data.Lbx,
                                fluid_component::electron_density),
               adiabatic_index);

  PushParameters param{
      cfgparser->get_delt(),
      {light_speed, adiabatic_index, 0.0, qme, delx, dely, delz},
      {light_speed, adiabatic_index, qme, 0.0, electron_entropy},
      {delx, dely, delz},
      {delx, dely, delz},
      engine::compute_ssor2_coefficients(light_speed, delx, dely, delz),
      {100, 1.0e-5},
  };
  return param;
}

void HybridApplication::compute_phase_speed(const PushParameters& param)
{
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).compute_phase_speed_cell(param.phase);
  }
  exchange_halo({HaloPhaseCell});
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).compute_phase_speed_face();
  }
}

void HybridApplication::advance_field_fluid(const PushParameters& param)
{
  // MC2 fluxes; edge electric values need two ghost cells for the Lb-1 CT update
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).compute_mc2_flux(param.delt, param.fluid);
  }
  exchange_halo({HaloFieldFlux});

  // magnetic field
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).advance_magnetic(param.delt, param.grid_spacing);
  }
  exchange_halo({HaloWorkFieldStaggered});

  // fluid
  for (auto& chunk_ptr : chunkvec) {
    auto& chunk = static_cast<HybridChunk&>(*chunk_ptr);
    chunk.magnetic_face_to_cell();
    chunk.advance_fluid(param.delt, param.fluid, param.grid_spacing, param.flux_spacing);
  }
  exchange_halo({HaloWorkFluid, HaloWorkFieldCell});
}

void HybridApplication::solve_ohm(const PushParameters& param, int stage_index, std::ostream& log)
{
  // moments and source term
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr)
        .compute_ohm_moment(param.phase.ion_charge_to_mass, param.phase.electron_charge_to_mass);
  }
  exchange_halo({HaloOhmMoment});
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).compute_ohm_source(param.grid_spacing);
  }

  // global SSOR2 solve for the electric field
  engine::OhmSolveContext context = {
      [&](const engine::OhmSystemOperation& operation) {
        for (auto& chunk_ptr : chunkvec) {
          auto                  data   = static_cast<HybridChunk&>(*chunk_ptr).get_internal_data();
          engine::OhmSystemView system = {data.work_field_cell,
                                          data.ohm_source,
                                          data.Lbx,
                                          data.Ubx,
                                          data.Lby,
                                          data.Uby,
                                          data.Lbz,
                                          data.Ubz};
          operation(system);
        }
      },
      [&]() { exchange_halo({HaloWorkFieldCell}); },
      [&](nix::float64 error_sum, nix::float64 norm_sum) {
        const nix::float64 local_residual[2]  = {error_sum, norm_sum};
        nix::float64       global_residual[2] = {};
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
  if (!stats.converged) {
    throw std::runtime_error("Hybrid SSOR2 failed to converge at Ohm stage " +
                             std::to_string(stage_index));
  }

  // final E-field halo after the solve (width 2 per legacy), then two filter passes
  exchange_halo({HaloWorkFieldCell});
  for (int pass = 0; pass < 2; ++pass) {
    for (auto& chunk_ptr : chunkvec) {
      static_cast<HybridChunk&>(*chunk_ptr).filter_electric();
    }
    exchange_halo({HaloWorkFieldCell});
  }
}

void HybridApplication::average_work_state()
{
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).average_work_state();
  }
  exchange_halo({HaloWorkFluid, HaloWorkFieldCell});
}

void HybridApplication::advance_particles(const PushParameters& param, bool rollback)
{
  // push with the averaged work field
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).push_particle(param.delt);
  }

  // deposit before sorting so xv remains the accepted particle snapshot
  update_kinetic_moments();

  if (rollback) {
    for (auto& chunk_ptr : chunkvec) {
      static_cast<HybridChunk&>(*chunk_ptr).rollback_particle();
    }
  } else {
    migrate_particles();
  }
}

void HybridApplication::push_pcc2(const PushParameters& param, std::ostream& log)
{
  using Stage = engine::Pcc2Stage;

  // predictor
  advance_field_fluid(param);
  pcc2_stage_completed(Stage::PredictorField);
  solve_ohm(param, 1, log);
  pcc2_stage_completed(Stage::PredictorOhm);
  average_work_state();
  pcc2_stage_completed(Stage::PredictorAverage);

  // first corrector: particles are pushed for their moments, then rolled back
  advance_particles(param, true);
  pcc2_stage_completed(Stage::FirstCorrectorParticle);
  pcc2_stage_completed(Stage::FirstCorrectorMoment);
  advance_field_fluid(param);
  pcc2_stage_completed(Stage::FirstCorrectorField);
  solve_ohm(param, 2, log);
  pcc2_stage_completed(Stage::FirstCorrectorOhm);
  average_work_state();
  pcc2_stage_completed(Stage::FirstCorrectorAverage);

  // second corrector: the particle push is final
  advance_particles(param, false);
  pcc2_stage_completed(Stage::SecondCorrectorParticle);
  pcc2_stage_completed(Stage::SecondCorrectorMoment);
  advance_field_fluid(param);
  pcc2_stage_completed(Stage::SecondCorrectorField);
  solve_ohm(param, 3, log);
  pcc2_stage_completed(Stage::SecondCorrectorOhm);

  pcc2_stage_completed(Stage::Commit);
}

void HybridApplication::push()
{
  try {
    PushParameters param = make_push_parameters();
    require_kinetic_particles();

    std::ostringstream ssor_log;

    for (auto& chunk_ptr : chunkvec) {
      static_cast<HybridChunk&>(*chunk_ptr).copy_state_to_work();
    }

    // moments of the accepted particles; the phase speeds are evaluated once per step and
    // reused by all stages
    update_kinetic_moments();
    compute_phase_speed(param);

    push_pcc2(param, ssor_log);

    for (auto& chunk_ptr : chunkvec) {
      static_cast<HybridChunk&>(*chunk_ptr).commit_work_to_state();
    }

    if (thisrank == 0) {
      const std::filesystem::path diagnostic_root = "diagnostics";
      const auto                  ssor_dir        = diagnostic_root / "ssor";
      std::filesystem::create_directories(ssor_dir);
      auto slog = diag::open_output(ssor_dir / ("step_" + std::to_string(curstep + 1) + ".log"));
      slog << ssor_log.str();
    }
  } catch (const std::exception& e) {
    std::cerr << "Hybrid push() failed: " << e.what() << std::endl;
    throw;
  }
}
} // namespace hybrid
