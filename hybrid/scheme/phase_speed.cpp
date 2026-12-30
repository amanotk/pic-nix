// -*- C++ -*-
#include "phase_speed.hpp"

#include "workspace.hpp"

#include <algorithm>
#include <stdexcept>

namespace hybrid::component
{
namespace
{
/// maximum phase speeds at cell centers from the accepted state
void compute_phase_speed_cell(HybridChunk& chunk, StageWorkspace& w,
                              const engine::FluidParameters& parameters,
                              const engine::GridSpacing&     spacing)
{
  auto       data           = chunk.state();
  const auto charge_to_mass = kinetic_charge_to_mass(data.particles);
  // along a dimension without extent only the interior layer; the exchange of phase_cell
  // copies it to the ghost layers
  const int z_begin = chunk.has_zdim() ? 0 : data.Lbz;
  const int z_end   = chunk.has_zdim() ? static_cast<int>(w.phase_cell.shape()[0]) - 1 : data.Ubz;
  const int y_begin = chunk.has_ydim() ? 0 : data.Lby;
  const int y_end   = chunk.has_ydim() ? static_cast<int>(w.phase_cell.shape()[1]) - 1 : data.Uby;
  const int x_begin = chunk.has_xdim() ? 0 : data.Lbx;
  const int x_end   = chunk.has_xdim() ? static_cast<int>(w.phase_cell.shape()[2]) - 1 : data.Ubx;
  for (int iz = z_begin; iz <= z_end; ++iz) {
    for (int iy = y_begin; iy <= y_end; ++iy) {
      for (int ix = x_begin; ix <= x_end; ++ix) {
        const float64* fluid = &data.fluid(iz, iy, ix, 0);
        const float64* field = &data.field_cell(iz, iy, ix, 0);
        float64*       phase = &w.phase_cell(iz, iy, ix, 0, 0);
        if (data.num_species == 0) {
          engine::default_phase_speed(fluid, field, parameters, spacing, phase);
        } else {
          engine::default_phase_speed(fluid, field, data.num_species,
                                      &data.moment_kinetic(iz, iy, ix, 0, 0), charge_to_mass.data(),
                                      parameters, spacing, phase);
        }
      }
    }
  }
}

/// maximum Courant number delt * v / min(delx, dely, delz) over the cells (needs phase_cell)
float64 get_max_courant_number(HybridChunk& chunk, const StageWorkspace& w, float64 delt)
{
  // legacy PhaseSpeed::max_delt: the fastest signal in any direction against the finest spacing
  const auto    range      = chunk.cell_range();
  const float64 delta      = std::min({chunk.get_delx(), chunk.get_dely(), chunk.get_delz()});
  const auto&   phase_cell = w.phase_cell;
  float64       courant    = 0;
  for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
    for (int iy = range.Lby; iy <= range.Uby; ++iy) {
      for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
        float64 vmax = 0;
        for (int dir = 0; dir < num_phase_directions; ++dir) {
          vmax = std::max({vmax, phase_cell(iz, iy, ix, dir, 0), phase_cell(iz, iy, ix, dir, 1)});
        }
        courant = std::max(courant, delt * vmax / delta);
      }
    }
  }
  return courant;
}
} // namespace

void compute_phase_speed(SchemeServices& services, const PushParameters& param)
{
  StageProfile::Scope scope(services.profile(), "phase_speed");
  for (auto& chunk : services.chunks()) {
    compute_phase_speed_cell(chunk, chunk.workspace<StageWorkspace>(), param.fluid, param.spacing);
  }
  services.exchange_halo({StageWorkspace::halo_phase_cell()});
  for (auto& chunk : services.chunks()) {
    // maximum phase speeds at faces from the cell values (needs the phase_cell halo)
    auto& w = chunk.workspace<StageWorkspace>();
    w.mc2.compute_phase_face(w.phase_cell);
  }
}

void check_courant_number(SchemeServices& services, const PushParameters& param, int step)
{
  float64 courant = 0;
  for (auto& chunk : services.chunks()) {
    courant = std::max(
        courant, get_max_courant_number(chunk, chunk.workspace<StageWorkspace>(), param.delt));
  }
  services.allreduce_max(&courant, 1);
  require_courant_number(param, step, courant);
}

void require_courant_number(const PushParameters& param, int step, float64 courant)
{
  if (!(courant <= param.cfl_limit)) {
    throw std::runtime_error(fmt::format("Hybrid time step {} violates the CFL condition at step "
                                         "{}: Courant number {} exceeds cfl_max = {}",
                                         param.delt, step, courant, param.cfl_limit));
  }
}
} // namespace hybrid::component
