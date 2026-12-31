// -*- C++ -*-
#include "ohm.hpp"

#include "workspace.hpp"

#include "engine/filter.hpp"
#include "engine/resistivity.hpp"
#include "ohm/hybrid_ohm.hpp"

#include <algorithm>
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

///
/// add eta q J to the source, with the charge moment q: the collisions drive the current as an
/// electric field -eta J, so that E = eta J where the electron inertia is negligible. With the
/// magnetic field at the corners it needs c rot B of the work state in curl_b.
///
void add_resistive_source(HybridChunk& chunk, StageWorkspace& w, const PushParameters& param)
{
  const auto    range       = chunk.cell_range();
  const auto    stride      = chunk.get_stride();
  const float64 light_speed = chunk.state().light_speed;
  const bool    corner      = chunk.state().magnetic_grid == MagneticGrid::Corner;
  auto&         source      = w.ohm.source;
  for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
    for (int iy = range.Lby; iy <= range.Uby; ++iy) {
      for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
        float64 electric[num_vector_components];
        if (corner) {
          // c rot B of the work state from the corners
          for (int c = 0; c < num_vector_components; ++c) {
            electric[c] = param.eta * w.curl_b(iz, iy, ix, c);
          }
        } else {
          engine::resistive_electric(w.work_field_cell, iz, iy, ix, stride, param.spacing,
                                     light_speed, param.eta, electric);
        }
        const float64 charge = source(iz, iy, ix, current_component::charge);
        for (int c = 0; c < num_vector_components; ++c) {
          source(iz, iy, ix, current_component::current_x + c) += charge * electric[c];
        }
      }
    }
  }
}

///
/// Start the solution of Ohm's law from the extrapolation of the last ones, if the chunk keeps
/// them; it stays the electric field of the work state otherwise. The extrapolation is quadratic
/// in time, which takes far fewer iterations than the last solution; a higher order amplifies the
/// errors of the solutions within the tolerance. The ghost cells are extrapolated as well.
///
void extrapolate_electric(HybridChunk& chunk, StageWorkspace& w)
{
  static_assert(HybridChunk::num_electric_history == 3);
  constexpr float64 weights[4][3] = {{0, 0, 0}, {1, 0, 0}, {2, -1, 0}, {3, -3, 1}};

  auto        data    = chunk.state();
  const auto& history = data.electric_history;
  if (data.electric_history_count == 0) {
    return;
  }
  const float64* weight = weights[data.electric_history_count];
  for (int iz = 0; iz < static_cast<int>(history.shape()[0]); ++iz) {
    for (int iy = 0; iy < static_cast<int>(history.shape()[1]); ++iy) {
      for (int ix = 0; ix < static_cast<int>(history.shape()[2]); ++ix) {
        const float64* e = &history(iz, iy, ix, 0);
        for (int c = 0; c < num_vector_components; ++c) {
          w.work_field_cell(iz, iy, ix, field_component::electric_x + c) =
              weight[0] * e[c] + weight[1] * e[num_vector_components + c] +
              weight[2] * e[2 * num_vector_components + c];
        }
      }
    }
  }
}

/// keep the solution of Ohm's law for extrapolate_electric(), before the filter (which would spoil
/// the extrapolation at the grid scale) and with its halo
void store_electric(HybridChunk& chunk, const StageWorkspace& w)
{
  auto  data    = chunk.state();
  auto& history = data.electric_history;
  if (history.size() == 0) {
    return;
  }
  for (int iz = 0; iz < static_cast<int>(history.shape()[0]); ++iz) {
    for (int iy = 0; iy < static_cast<int>(history.shape()[1]); ++iy) {
      for (int ix = 0; ix < static_cast<int>(history.shape()[2]); ++ix) {
        float64* e = &history(iz, iy, ix, 0);
        for (int c = 0; c < num_vector_components; ++c) {
          e[2 * num_vector_components + c] = e[num_vector_components + c];
          e[num_vector_components + c]     = e[c];
          e[c] = w.work_field_cell(iz, iy, ix, field_component::electric_x + c);
        }
      }
    }
  }
  data.electric_history_count =
      std::min(data.electric_history_count + 1, HybridChunk::num_electric_history);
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
    auto       system = w.ohm.view(w.work_field_cell, {offset[0], offset[1], offset[2]});

    // only the cells whose electric field is unknown
    const auto range = chunk.get_ohm_range();
    system.offset[0] += range.Lbz - system.Lbz;
    system.offset[1] += range.Lby - system.Lby;
    system.offset[2] += range.Lbx - system.Lbx;
    system.Lbz = range.Lbz;
    system.Ubz = range.Ubz;
    system.Lby = range.Lby;
    system.Uby = range.Uby;
    system.Lbx = range.Lbx;
    system.Ubx = range.Ubx;
    return system;
  }

  void exchange_electric() override
  {
    services.exchange_halo({StageWorkspace::halo_work_field_cell()});
  }

  bool has_boundary(int index) const override
  {
    return chunks[index]->has_physical_boundary();
  }

  void set_boundary_electric(int index) override
  {
    chunks[index]->set_boundary_halo(StageWorkspace::halo_work_field_cell());
  }

  void allreduce_sum(float64* values, int count) override
  {
    StageProfile::Scope scope(services.profile(), "ohm_reduce");
    services.allreduce_sum(values, count);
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
    auto& w = chunk.workspace<StageWorkspace>();
    compute_ohm_source(chunk, w, param.spacing);
    if (param.eta > 0) {
      add_resistive_source(chunk, w, param);
    }
    extrapolate_electric(chunk, w);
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
  for (auto& chunk : services.chunks()) {
    store_electric(chunk, chunk.workspace<StageWorkspace>());
  }
  for (int pass = 0; pass < filter_passes; ++pass) {
    for (auto& chunk : services.chunks()) {
      filter_electric(chunk, chunk.workspace<StageWorkspace>());
    }
    services.exchange_halo({StageWorkspace::halo_work_field_cell()});
  }
}
} // namespace hybrid::component
