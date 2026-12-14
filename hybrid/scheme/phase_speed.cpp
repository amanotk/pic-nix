// -*- C++ -*-
#include "phase_speed.hpp"

#include <algorithm>
#include <stdexcept>

namespace hybrid::component
{
void compute_phase_speed(SchemeServices& services, const PushParameters& param)
{
  StageProfile::Scope scope(services.profile(), "phase_speed");
  for (auto& chunk : services.chunks()) {
    chunk.compute_phase_speed_cell(param.phase);
  }
  services.exchange_halo({HybridChunk::halo_phase_cell()});
  for (auto& chunk : services.chunks()) {
    chunk.compute_phase_speed_face();
  }
}

void check_courant_number(SchemeServices& services, const PushParameters& param, int step)
{
  float64 courant = 0;
  for (const auto& chunk : services.chunks()) {
    courant = std::max(courant, chunk.get_max_courant_number(param.delt));
  }
  courant = services.allreduce_max(courant);
  if (!(courant <= param.cfl_limit)) {
    throw std::runtime_error(fmt::format("Hybrid time step {} violates the CFL condition at step "
                                         "{}: Courant number {} exceeds cfl_max = {}",
                                         param.delt, step, courant, param.cfl_limit));
  }
}
} // namespace hybrid::component
