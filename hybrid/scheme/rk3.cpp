// -*- C++ -*-
#include "rk3.hpp"

#include "field_fluid.hpp"
#include "ohm.hpp"
#include "phase_speed.hpp"
#include "workspace.hpp"

#include "engine/rk3.hpp"

namespace hybrid
{
const char* QntfRk3Scheme::name() const
{
  return "rk3";
}

std::unique_ptr<Workspace> QntfRk3Scheme::create_workspace(const HybridChunk& chunk) const
{
  return make_rk3_workspace(chunk);
}

void QntfRk3Scheme::initialize(StepContext&, bool)
{
}

void QntfRk3Scheme::step(StepContext& context)
{
  auto&       services = context.services;
  const auto& param    = context.param;

  component::copy_state_to_work(services);

  // the phase speeds are evaluated once per step and reused by all stages
  component::compute_phase_speed(services, param);
  component::check_courant_number(services, param, context.step);

  // legacy RK3::push: each stage solves Ohm's law (no filter) for the state of the stage
  static constexpr const char* stage_names[] = {"Rk3Stage1", "Rk3Stage2", "Rk3Stage3"};
  for (int stage = 0; stage < static_cast<int>(engine::tvd_rk3_stages.size()); ++stage) {
    component::solve_ohm(services, param, context.step, stage + 1, 0, context.ohm_log);
    component::advance_field_fluid_rk3(services, param, engine::tvd_rk3_stages[stage]);
    services.stage_completed(stage_names[stage]);
  }

  component::commit_work_to_state(services);
}
} // namespace hybrid
