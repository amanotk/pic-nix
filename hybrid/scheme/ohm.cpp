// -*- C++ -*-
#include "ohm.hpp"

#include <iostream>

namespace hybrid::component
{
void solve_ohm(SchemeServices& services, const PushParameters& param, int step, int stage_index,
               int filter_passes, std::ostream& log)
{
  StageProfile::Scope scope(services.profile(), "ohm");

  // moments and source term
  for (auto& chunk : services.chunks()) {
    chunk.compute_ohm_moment(param.phase.ion_charge_to_mass, param.phase.electron_charge_to_mass);
  }
  services.exchange_halo({HybridChunk::halo_ohm_moment()});
  for (auto& chunk : services.chunks()) {
    chunk.compute_ohm_source(param.grid_spacing);
  }

  // global SSOR2 solve for the electric field
  engine::OhmSolveContext context = {
      [&](const engine::OhmSystemOperation& operation) {
        for (auto& chunk : services.chunks()) {
          auto                  data   = chunk.get_internal_data();
          engine::OhmSystemView system = data.ohm.view(data.work_field_cell);
          operation(system);
        }
      },
      [&]() { services.exchange_halo({HybridChunk::halo_work_field_cell()}); },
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
  services.exchange_halo({HybridChunk::halo_work_field_cell()});
  for (int pass = 0; pass < filter_passes; ++pass) {
    for (auto& chunk : services.chunks()) {
      chunk.filter_electric();
    }
    services.exchange_halo({HybridChunk::halo_work_field_cell()});
  }
}
} // namespace hybrid::component
