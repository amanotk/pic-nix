// -*- C++ -*-
#include "ohm.hpp"

#include "workspace.hpp"

#include "engine/filter.hpp"
#include "ohm/hybrid_ohm.hpp"

#include <iostream>
#include <stdexcept>
#include <vector>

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

///
/// the Ohm's law systems of the stage workspaces of the chunks, with the work_field_cell halo
/// exchange
///
class StageOhmAccessor : public HybridOhm::Accessor
{
public:
  explicit StageOhmAccessor(SchemeServices& services) : services(services)
  {
    for (auto& chunk : services.chunks()) {
      chunks.push_back(&chunk);
    }
  }

  engine::OhmSystemView get_system(int index) const override
  {
    auto&      chunk  = *chunks[index];
    auto&      w      = chunk.workspace<StageWorkspace>();
    const auto offset = chunk.get_offset();
    return w.ohm.view(w.work_field_cell, {offset[0], offset[1], offset[2]});
  }

  void exchange_electric() override
  {
    services.exchange_halo({StageWorkspace::halo_work_field_cell()});
  }

  std::pair<float64, float64> allreduce_sum(float64 first, float64 second) override
  {
    StageProfile::Scope scope(services.profile(), "ohm_reduce");
    return services.allreduce_sum(first, second);
  }

  int get_num_chunks() const override
  {
    return static_cast<int>(chunks.size());
  }

private:
  SchemeServices&           services;
  std::vector<HybridChunk*> chunks;
};
} // namespace

void solve_ohm(SchemeServices& services, const PushParameters& param, int step, int stage_index,
               int filter_passes, std::ostream& log)
{
  StageProfile::Scope scope(services.profile(), "ohm");

  // moments and source term
  for (auto& chunk : services.chunks()) {
    compute_ohm_moment(chunk, chunk.workspace<StageWorkspace>(), param.fluid.ion_charge_to_mass,
                       param.fluid.electron_charge_to_mass);
  }
  services.exchange_halo({StageWorkspace::halo_ohm_moment()});
  for (auto& chunk : services.chunks()) {
    compute_ohm_source(chunk, chunk.workspace<StageWorkspace>(), param.spacing);
  }

  // global solve for the electric field
  auto& solver = services.ohm_solver();
  auto  ohm    = std::dynamic_pointer_cast<HybridOhm>(solver.get_interface());
  if (ohm == nullptr) {
    throw std::logic_error("Hybrid Ohm's law solver must be a HybridOhm");
  }
  ohm->set_monitor([&](int iteration, const OhmSolveStats& stats) {
    log << "iter=" << iteration << ", error=" << stats.relative_residual << "\n";
  });
  StageOhmAccessor accessor(services);
  const int        status = solver.solve(accessor);
  ohm->set_monitor(nullptr);
  if (status != 0) {
    throw std::runtime_error(
        fmt::format("Hybrid Ohm's law solve failed at step {} stage {}", step, stage_index));
  }
  const auto& stats = ohm->get_stats();
  log << "# Ohm stage " << stage_index << ": iterations=" << stats.iterations
      << " converged=" << (stats.converged ? "true" : "false") << "\n";
  if (!stats.converged && services.is_root()) {
    // as in the legacy code, the last iterate is used
    std::cerr << fmt::format("warning: Hybrid Ohm's law solver did not converge at step {} "
                             "Ohm stage {}: iterations={}, error={}",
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
