// -*- C++ -*-
#include "pcc2.hpp"

#include "field_fluid.hpp"
#include "kinetic.hpp"
#include "ohm.hpp"
#include "phase_speed.hpp"
#include "workspace.hpp"

namespace hybrid
{
const char* HybridPcc2Scheme::name() const
{
  return "pcc2";
}

std::unique_ptr<Workspace> HybridPcc2Scheme::create_workspace(const HybridChunk& chunk) const
{
  return make_stage_workspace(chunk);
}

void HybridPcc2Scheme::initialize(StepContext& context, bool restart)
{
  component::sort_particles(context.services);

  // moments of the initial particles, so that the initial output includes them; the step
  // deposits them again before use, and a restart keeps the loaded moments
  if (!restart) {
    component::update_kinetic_moments(context.services, context.model.num_kinetic_species,
                                      context.model.moment_filter);
  }
}

void HybridPcc2Scheme::step(StepContext& context)
{
  auto&         services        = context.services;
  const auto&   param           = context.param;
  const int     species         = context.model.num_kinetic_species;
  const int     step            = context.step;
  const int     moment_filter   = context.model.moment_filter;
  const int     electric_filter = context.model.electric_filter;
  std::ostream& log             = context.ohm_log;

  component::require_kinetic_particles(services);
  component::copy_state_to_work(services);

  // moments of the accepted particles; the phase speeds are evaluated once per step and reused
  // by all stages
  component::update_kinetic_moments(services, species, moment_filter);
  component::compute_phase_speed(services, param);
  component::check_courant_number(services, param, step);

  // predictor
  component::advance_field_fluid(services, param);
  services.stage_completed("PredictorField");
  component::solve_ohm(services, param, step, 1, electric_filter, log);
  component::average_work_state(services);

  // first corrector: particles are pushed for their moments, then rolled back
  component::advance_particles(services, param, species, moment_filter, true);
  component::advance_field_fluid(services, param);
  services.stage_completed("FirstCorrectorField");
  component::solve_ohm(services, param, step, 2, electric_filter, log);
  component::average_work_state(services);

  // second corrector: the particle push is final
  component::advance_particles(services, param, species, moment_filter, false);
  component::advance_field_fluid(services, param);
  services.stage_completed("SecondCorrectorField");
  component::solve_ohm(services, param, step, 3, electric_filter, log);

  component::commit_work_to_state(services);
}
} // namespace hybrid
