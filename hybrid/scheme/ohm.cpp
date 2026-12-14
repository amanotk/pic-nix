// -*- C++ -*-
#include "ohm.hpp"

#include "workspace.hpp"

#include "engine/filter.hpp"

#include <iostream>

namespace hybrid::component
{
namespace
{
/// fluid and kinetic moments entering Ohm's law
void compute_ohm_moment(HybridChunk& chunk, StageWorkspace& w, float64 ion_charge_to_mass,
                        float64 electron_charge_to_mass)
{
  auto       data           = chunk.state();
  const auto charge_to_mass = kinetic_charge_to_mass(data.particles);
  w.ohm.compute_moment(w.work_fluid, data.moment_kinetic, data.num_species, charge_to_mass.data(),
                       ion_charge_to_mass, electron_charge_to_mass);
}

/// source term of Ohm's law (needs the Ohm moment halo)
void compute_ohm_source(HybridChunk& chunk, StageWorkspace& w, const engine::GridSpacing& spacing)
{
  w.ohm.compute_source(w.work_field_cell, chunk.state().light_speed, spacing.x, spacing.y,
                       spacing.z);
}

/// one pass of the electric field filter (needs the work_field_cell halo)
void filter_electric(HybridChunk& chunk, StageWorkspace& w)
{
  engine::filter_electric_once(w.work_field_cell, w.filter_scratch, chunk.cell_range(),
                               chunk.has_zdim(), chunk.has_ydim(), chunk.has_xdim());
}
} // namespace

void solve_ohm(SchemeServices& services, const PushParameters& param, int step, int stage_index,
               int filter_passes, std::ostream& log)
{
  StageProfile::Scope scope(services.profile(), "ohm");

  // moments and source term
  for (auto& chunk : services.chunks()) {
    compute_ohm_moment(chunk, chunk.workspace<StageWorkspace>(), param.phase.ion_charge_to_mass,
                       param.phase.electron_charge_to_mass);
  }
  services.exchange_halo({StageWorkspace::halo_ohm_moment()});
  for (auto& chunk : services.chunks()) {
    compute_ohm_source(chunk, chunk.workspace<StageWorkspace>(), param.grid_spacing);
  }

  // global SSOR2 solve for the electric field
  engine::OhmSolveContext context = {
      [&](const engine::OhmSystemOperation& operation) {
        for (auto& chunk : services.chunks()) {
          auto&                 w      = chunk.workspace<StageWorkspace>();
          engine::OhmSystemView system = w.ohm.view(w.work_field_cell);
          operation(system);
        }
      },
      [&]() { services.exchange_halo({StageWorkspace::halo_work_field_cell()}); },
      [&](float64 error_sum, float64 norm_sum) {
        StageProfile::Scope reduce_scope(services.profile(), "ohm_reduce");
        return services.allreduce_sum(error_sum, norm_sum);
      },
      [&](int iteration, const engine::OhmSolveStats& stats) {
        log << "iter=" << iteration << ", error=" << stats.relative_residual << "\n";
      },
  };
  engine::LegacySsor2 solver(param.ssor2_coefficients, param.ssor2_config);
  const auto          stats = solver.solve(context);
  log << "# Ohm stage " << stage_index << ": iterations=" << stats.iterations
      << " converged=" << (stats.converged ? "true" : "false") << "\n";
  if (!stats.converged && services.is_root()) {
    // as in the legacy code, the last iterate is used
    std::cerr << fmt::format("warning: Hybrid SSOR2 did not converge at step {} Ohm stage {}: "
                             "iterations={}, error={}",
                             step, stage_index, stats.iterations, stats.relative_residual)
              << std::endl;
  }

  // final E-field halo after the solve (width 2 per legacy), then the filter passes
  services.exchange_halo({StageWorkspace::halo_work_field_cell()});
  for (int pass = 0; pass < filter_passes; ++pass) {
    for (auto& chunk : services.chunks()) {
      filter_electric(chunk, chunk.workspace<StageWorkspace>());
    }
    services.exchange_halo({StageWorkspace::halo_work_field_cell()});
  }
}
} // namespace hybrid::component
