// -*- C++ -*-
#include "hybrid_application.hpp"
#include "hybrid_cfgparser.hpp"

#include "hybrid_chunk.hpp"
#include "hybrid_diag.hpp"

#include "diag/field.hpp"
#include "diag/fluid.hpp"
#include "diag/history.hpp"
#include "diag/hybrid_diag.hpp"
#include "diag/particle.hpp"
#include "engine/particle_field.hpp"

#if PICNIX_ENABLE_ASCENT
#include "diag/ascent.hpp"
#endif

#include "ohm/hybrid_ohm_factory.hpp"

#include "nix/diag/load.hpp"
#include "nix/diag/resource.hpp"
#include "nix/diag/tracker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace hybrid
{
using LoadDiag          = nix::LoadDiag<HybridDiag, HybridPacker>;
using ResourceDiag      = nix::ResourceDiag<HybridDiag>;
using PickupTrackerDiag = nix::PickupTrackerDiag<HybridDiag, HybridPacker>;
using TrackerDiag       = nix::TrackerDiag<HybridDiag, HybridPacker>;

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

int HybridApplicationInterface::get_species_count(const nix::json&)
{
  return -1;
}

void HybridApplicationInterface::gather_field(HybridChunk& chunk, int species,
                                              const std::vector<int>& index, float64* eb)
{
  static_cast<HybridApplication*>(app_pointer)->gather_field(chunk, species, index, eb);
}

void HybridApplication::gather_field(HybridChunk& chunk, int species, const std::vector<int>& index,
                                     float64* eb)
{
  const int  layer = engine::get_shape_reach(chunk.get_order());
  const auto field = scheme_->get_particle_field(chunk, make_push_parameters(), layer);
  engine::gather_particle_field(chunk, *chunk.state().particles[species], field, index, eb);
}

int HybridApplication::get_num_species() const
{
  return model_.num_kinetic_species;
}

std::unique_ptr<nix::CfgParser> HybridApplication::create_cfgparser()
{
  auto interface = std::static_pointer_cast<HybridApplicationInterface>(get_interface());
  return std::make_unique<HybridCfgParser>(
      [interface](const nix::json& parameter) {
        return interface != nullptr ? interface->get_domain_length(parameter) : 0.0;
      },
      [interface](const nix::json& parameter) {
        return interface != nullptr ? interface->get_species_count(parameter) : -1;
      });
}

HybridApplication::HybridApplication(int argc, char** argv, PtrInterface interface)
    : base_type(argc, argv, std::move(interface))
{
}

void HybridApplication::initialize(int argc, char** argv)
{
  base_type::initialize(argc, argv);
  // PETSc, in a build with it; the command line is not PETSc's (its options come from
  // `[parameter.ohm_petsc]` or the PETSC_OPTIONS environment variable)
  assert_mpi(elliptic::Solver::initialize(nullptr, nullptr) == 0,
             "failed to initialize the elliptic solver backend");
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
  // the solver holds PETSc objects
  ohm_solver_.reset();
  assert_mpi(elliptic::Solver::finalize() == 0, "failed to finalize the elliptic solver backend");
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
#if PICNIX_ENABLE_ASCENT
  if (AscentDiag::count_entries(cfgparser->get_diagnostic()) > 1) {
    throw std::invalid_argument("only one ascent diagnostic is supported");
  }
#endif

  for (const auto& diagnostic : cfgparser->get_diagnostic()) {
    const std::string name = diagnostic.value("name", std::string{});
    if (name == FieldDiag::diag_name || name == FluidDiag::diag_name) {
      // an error at the start and not at the first output
      HybridGridDiag::get_decimated_dims(ndims, cdims, HybridGridDiag::get_decimate(diagnostic));
    }
  }

  base_type::initialize_diagnostic();

  // a fresh ADIOS2 run starts the numbered datasets of each prefix again
  if (get_iomode() == "adios" && is_initial_run()) {
    std::set<std::string> prefixes;
    for (const auto& diagnostic : cfgparser->get_diagnostic()) {
      const std::string name = diagnostic.value("name", std::string{});
      if (name == FieldDiag::diag_name || name == FluidDiag::diag_name ||
          name == ParticleDiag::diag_name || name == LoadDiag::diag_name ||
          TrackerDiag::match_name(name)) {
        prefixes.insert(diagnostic.value("prefix", name));
      }
    }
    for (const auto& prefix : prefixes) {
      nix::AdiosWriter::prepare_fresh_run(get_basedir(), prefix);
    }
  }

  auto interface = std::static_pointer_cast<HybridApplicationInterface>(get_interface());
  diagvec.push_back(std::make_unique<HistoryDiag>(interface));
  diagvec.push_back(std::make_unique<FieldDiag>(interface));
  diagvec.push_back(std::make_unique<FluidDiag>(interface));
  diagvec.push_back(std::make_unique<ParticleDiag>(interface));
  diagvec.push_back(std::make_unique<LoadDiag>(interface));
  diagvec.push_back(std::make_unique<ResourceDiag>(interface));
  diagvec.push_back(std::make_unique<PickupTrackerDiag>(interface));
  diagvec.push_back(std::make_unique<TrackerDiag>(interface));
#if PICNIX_ENABLE_ASCENT
  diagvec.push_back(std::make_unique<AscentDiag>(interface));
#endif
}

ChunkRange HybridApplication::chunks()
{
  return {chunkvec.begin(), chunkvec.end()};
}

bool HybridApplication::single_chunk() const
{
  return nprocess == 1 && chunkvec.size() == 1;
}

bool HybridApplication::is_root() const
{
  return thisrank == 0;
}

void HybridApplication::allreduce_sum(float64* values, int count)
{
  StageProfile::WaitScope wait(profile_);
  MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}

int64 HybridApplication::allreduce_sum(int64 value)
{
  StageProfile::WaitScope wait(profile_);
  int64                   global = 0;
  MPI_Allreduce(&value, &global, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
  return global;
}

void HybridApplication::allreduce_max(float64* values, int count)
{
  StageProfile::WaitScope wait(profile_);
  MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
}

elliptic::Solver& HybridApplication::ohm_solver()
{
  return *ohm_solver_;
}

StageProfile& HybridApplication::profile()
{
  return profile_;
}

void HybridApplication::stage_completed(const char* name)
{
  field_stage_completed(name);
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
    {
      StageProfile::WaitScope wait(profile_);
      for (const auto& request : requests) {
        chunk.halo_wait(request);
      }
    }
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
  exchange_halo({HybridChunk::halo_electron_entropy()});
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
  // the examples have set the particles after the first estimate of the load
  for (auto& chunk_ptr : chunkvec) {
    chunk_ptr->reset_load();
  }
  attach_workspaces();
  set_chunk_communicators();
  // a restart keeps the loaded entropy
  if (argparser->get_load() == "") {
    initialize_electron_entropy();
  }
  restore_accepted_halos();
  infer_ion_fluid();
  // state derived from the initial one (the kinetic moments for the initial output); a restart
  // keeps the loaded state
  {
    const PushParameters param = make_push_parameters();
    std::ostringstream   no_log;
    no_log.setstate(std::ios_base::badbit);
    StepContext context{*this, model_, param, curstep, no_log};
    scheme_->initialize(context, argparser->get_load() != "");
  }
}

void HybridApplication::attach_workspaces()
{
  for (auto& chunk_ptr : chunkvec) {
    auto& chunk = static_cast<HybridChunk&>(*chunk_ptr);
    if (!chunk.has_workspace()) {
      chunk.set_workspace(scheme_->create_workspace(chunk));
    }
  }
}

void HybridApplication::create_ohm_solver()
{
  // every chunk has the same grid spacing and speed of light
  auto&        chunk        = static_cast<HybridChunk&>(*chunkvec.front());
  const Dims3D global_dims  = {ndims[0], ndims[1], ndims[2]};
  const auto   coefficients = compute_ohm_coefficients(
      chunk.state().light_speed, chunk.get_delx(), chunk.get_dely(), chunk.get_delz(),
      chunk.has_xdim(), chunk.has_ydim(), chunk.has_zdim());
  ohm_solver_ =
      std::make_unique<elliptic::Solver>(make_ohm_solver(global_dims, coefficients, ohm_config_));
}

void HybridApplication::read_push_configuration()
{
  auto parameter = cfgparser->get_parameter();

  // scheme of the model (normalize_parameters checks the `scheme` key against it)
  scheme_ = make_scheme(model_);

  // sampling of the times of every process
  const auto application = cfgparser->get_application();
  if (!performance_.configure(application)) {
    throw std::invalid_argument("invalid `application.performance` configuration");
  }
  if (application.contains("performance")) {
    const auto rank = application["performance"].value("rank", json("stats"));
    if (rank != "stats" && rank != "full") {
      throw std::invalid_argument("`rank` of `application.performance` must be stats or full");
    }
    performance_full_ = rank == "full";
  }

  // Ohm's law solver and CFL limit
  ohm_config_.name           = parameter.value("ohm_solver", std::string("cg"));
  ohm_config_.preconditioner = parameter.value("ohm_preconditioner", std::string("jacobi"));
  ohm_config_.max_iterations = parameter.value("ohm_max_iterations", 100);
  ohm_config_.tolerance      = parameter.value("ohm_tolerance", 1.0e-5);
  cfl_limit_                 = parameter.value("cfl_max", 1.0);
  ohm_log_                   = parameter.value("ohm_log", false);
  if (parameter.contains("ohm_preconditioner") && ohm_config_.name != "cg") {
    throw std::invalid_argument("Hybrid ohm_preconditioner applies only to ohm_solver = \"cg\"");
  }
  if (parameter.contains("ohm_petsc") && ohm_config_.name != "petsc") {
    throw std::invalid_argument("Hybrid ohm_petsc applies only to ohm_solver = \"petsc\"");
  }
  if (ohm_config_.name == "petsc") {
    // the PETSc grid is periodic
    for (int dir = 0; dir < 3; ++dir) {
      if (chunkmap->get_neighbor_coord(0, -1, dir) < 0) {
        throw std::invalid_argument("Hybrid ohm_solver = \"petsc\" requires a periodic domain");
      }
    }
  }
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
  check_resistive_time_step();
  create_ohm_solver();
  if (parameter.contains("ohm_petsc")) {
    if (!parameter["ohm_petsc"].is_object() ||
        ohm_solver_->set_option(parameter["ohm_petsc"]) != 0) {
      throw std::invalid_argument("Hybrid ohm_petsc must be a table of valid PETSc options");
    }
  }
}

void HybridApplication::check_resistive_time_step() const
{
  if (std::string_view(scheme_->name()) == "ab3") {
    return; // part of its Courant number
  }
  // the explicit diffusion of the magnetic field limits resistivity delt sum_d 1 / delta_d^2 to 1/2
  auto&   chunk = *chunkvec.front();
  float64 sum   = 0;
  if (ndims[2] > 1) {
    sum += 1 / (chunk.get_delx() * chunk.get_delx());
  }
  if (ndims[1] > 1) {
    sum += 1 / (chunk.get_dely() * chunk.get_dely());
  }
  if (ndims[0] > 1) {
    sum += 1 / (chunk.get_delz() * chunk.get_delz());
  }
  const float64 number = model_.resistivity * cfgparser->get_delt() * sum;
  if (number > 0.5) {
    throw std::invalid_argument(fmt::format(
        "Hybrid `resistivity` = {} needs a smaller `delt`: resistivity * delt * sum(1 / delta^2) "
        "= {} exceeds 0.5",
        model_.resistivity, number));
  }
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
    const auto grid = model_.scheme == "ab3" ? MagneticGrid::Corner : MagneticGrid::Face;
    if (data.magnetic_grid != grid) {
      throw std::invalid_argument(
          fmt::format("Hybrid chunk {} does not have the magnetic field on the grid of scheme = "
                      "\"{}\": a checkpoint of \"ab3\" can only be restarted with \"ab3\", and "
                      "one of another scheme not with it",
                      chunk_ptr->get_id(), model_.scheme));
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

void HybridApplication::initialize_electron_entropy()
{
  int invalid = 0;
  for (auto& chunk_ptr : chunkvec) {
    if (!static_cast<HybridChunk&>(*chunk_ptr).initialize_electron_entropy()) {
      invalid = 1;
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (invalid != 0) {
    throw std::invalid_argument("Hybrid initial electron fluid needs a positive density and a "
                                "finite nonnegative pressure in every cell");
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

    // a charged ion fluid with kinetic species (generalized hybrid)
    model_.ion_fluid = density != 0;
  }

  json log = {
      {"model", model_name(model_.kind)},
      {"scheme", scheme_->name()},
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
  // a particle moves by less than a cell (see engine::push_particles()), hence at most to a
  // neighbor of its chunk
  for (auto& chunk_ptr : chunkvec) {
    static_cast<HybridChunk&>(*chunk_ptr).prepare_particle_migration();
  }
  for (auto& chunk_ptr : chunkvec) {
    auto& chunk = static_cast<HybridChunk&>(*chunk_ptr);
    chunk.particle_boundary_pack();
    chunk.particle_boundary_begin();
  }
  {
    StageProfile::WaitScope wait(profile_);
    for (auto& chunk_ptr : chunkvec) {
      static_cast<HybridChunk&>(*chunk_ptr).particle_boundary_probe(true);
    }
  }
  for (auto& chunk_ptr : chunkvec) {
    auto& chunk = static_cast<HybridChunk&>(*chunk_ptr);
    {
      StageProfile::WaitScope wait(profile_);
      chunk.particle_boundary_wait();
    }
    chunk.particle_boundary_end();
    chunk.particle_boundary_unpack();
    chunk.reset_load();
  }
}

bool HybridApplication::is_push_needed()
{
  return curtime < argparser->get_physical_time_max();
}

void HybridApplication::field_stage_completed(const char*)
{
}

PushParameters HybridApplication::make_push_parameters()
{
  auto& first_chunk = static_cast<HybridChunk&>(*chunkvec.front());
  return hybrid::make_push_parameters(model_, first_chunk, cfgparser->get_delt(), cfl_limit_);
}

void HybridApplication::push()
{
  const float64 wclock1 = nix::wall_clock();
  profile_.reset();

  try {
    StageProfile::Scope scope(profile_, "other");

    const PushParameters param = make_push_parameters();

    // GS history, only kept if requested
    std::ostringstream ohm_log_text;
    if (!ohm_log_ || thisrank != 0) {
      ohm_log_text.setstate(std::ios_base::badbit);
    }

    StepContext context{*this, model_, param, curstep, ohm_log_text};
    scheme_->step(context);

    if (ohm_log_ && thisrank == 0) {
      StageProfile::Scope log_scope(profile_, "ohm_log");
      const auto          ohm_dir = std::filesystem::path(get_basedir()) / "ohm";
      std::filesystem::create_directories(ohm_dir);
      auto slog = diag::open_output(ohm_dir / ("step_" + std::to_string(curstep + 1) + ".log"));
      slog << ohm_log_text.str();
    }
  } catch (const std::exception& e) {
    std::cerr << "Hybrid push() failed: " << e.what() << std::endl;
    throw;
  }

  // wall-clock time of the push and of its stages on this rank
  json log = {{"elapsed", nix::wall_clock() - wclock1}, {"stage", profile_.get_elapsed()}};
  logger->append(curstep, "push", log);

  // the times of every process on the sampled steps
  if (performance_.is_sample(curstep)) {
    json performance = gather_profile(profile_, performance_full_);
    logger->append(curstep, "performance", performance);
  }
}
} // namespace hybrid
