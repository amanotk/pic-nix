// -*- C++ -*-
#include "ab3.hpp"

#include "field_fluid.hpp"
#include "kinetic.hpp"
#include "ohm.hpp"
#include "phase_speed.hpp"
#include "workspace.hpp"

#include "engine/ab3_stability.hpp"
#include "engine/corner.hpp"
#include "engine/entropy.hpp"
#include "engine/interpolation.hpp"
#include "engine/particle.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace hybrid
{
namespace
{
/// call function(op) with the CornerOperator of the dimensions of the chunk
template <typename Function>
void with_corner_operator(const HybridChunk& chunk, Function&& function)
{
  engine::dispatch_dimensions(
      chunk.has_zdim(), chunk.has_ydim(), chunk.has_xdim(), [&](auto z, auto y, auto x) {
        function(
            engine::CornerOperator<decltype(z)::value, decltype(y)::value, decltype(x)::value>{});
      });
}

/// weights of the steps n, n - 1 and n - 2 in the Adams-Bashforth extrapolation to n + 1/2, with
/// the given number of previous steps at hand
std::array<float64, 3> extrapolation_weights(int history_count)
{
  if (history_count == 0) {
    return {1.0, 0.0, 0.0};
  }
  if (history_count == 1) {
    return {1.5, -0.5, 0.0};
  }
  return {23.0 / 12, -16.0 / 12, 5.0 / 12};
}

/// c rot B at the cell centers from the corner magnetic field of the work state (needs its halo)
void compute_current(HybridChunk& chunk, StageWorkspace& w, const PushParameters& param)
{
  const auto    range       = chunk.cell_range();
  const float64 light_speed = param.fluid.light_speed;
  with_corner_operator(chunk, [&](auto op) {
    for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
      for (int iy = range.Lby; iy <= range.Uby; ++iy) {
        for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
          float64* current = &w.curl_b(iz, iy, ix, 0);
          op.curl_at_center(w.work_field_staggered, iz, iy, ix, field_component::magnetic_x,
                            param.spacing, current);
          for (int c = 0; c < num_vector_components; ++c) {
            current[c] *= light_speed;
          }
        }
      }
    }
  });
}

/// magnetic field of the work state at the cell centers from the corners (needs their halo)
void average_magnetic(HybridChunk& chunk, StageWorkspace& w)
{
  const auto range = chunk.cell_range();
  with_corner_operator(chunk, [&](auto op) {
    for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
      for (int iy = range.Lby; iy <= range.Uby; ++iy) {
        for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
          for (int c = field_component::magnetic_x; c <= field_component::magnetic_z; ++c) {
            w.work_field_cell(iz, iy, ix, c) =
                op.corner_to_center(w.work_field_staggered, iz, iy, ix, c);
          }
        }
      }
    }
  });
}

///
/// Rate of change of the electron entropy of the work state by advection and Ohmic heating eta J^2
/// (needs c rot B in curl_b)
///
void compute_entropy_rate(HybridChunk& chunk, StageWorkspace& w, const PushParameters& param)
{
  const auto    range  = chunk.cell_range();
  const auto    stride = chunk.get_stride();
  const float64 gamma  = param.fluid.adiabatic_index;
  for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
    for (int iy = range.Lby; iy <= range.Uby; ++iy) {
      for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
        float64 rate = engine::entropy_increment(w.work_entropy, w.work_fluid, iz, iy, ix, stride,
                                                 param.spacing, 1.0);
        if (param.eta > 0) {
          const float64* current = &w.curl_b(iz, iy, ix, 0);
          const float64  heating = param.eta * (current[0] * current[0] + current[1] * current[1] +
                                               current[2] * current[2]);
          const float64  density = w.work_fluid(iz, iy, ix, fluid_component::electron_density);
          rate += (gamma - 1) * heating / std::pow(density, gamma);
        }
        w.entropy_increment(iz, iy, ix) = rate;
      }
    }
  }
}

///
/// Replace the electric field and the entropy rate of the work state at n by their extrapolation
/// to n + 1/2, and store those at n in the history. The ghost cells of the electric field are
/// extrapolated as well.
///
void extrapolate(HybridChunk& chunk, StageWorkspace& w)
{
  auto       data    = chunk.state();
  auto&      history = data.history;
  const auto weight  = extrapolation_weights(data.history_count);

  constexpr int num_values = HybridChunk::num_history_components / 2;
  static_assert(num_values == num_vector_components + 1);

  const auto range = chunk.cell_range_with_ghost();
  for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
    for (int iy = range.Lby; iy <= range.Uby; ++iy) {
      for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
        float64* last     = &history(iz, iy, ix, 0);
        float64* previous = last + num_values;
        for (int c = 0; c < num_values; ++c) {
          float64&      value = c < num_vector_components
                                    ? w.work_field_cell(iz, iy, ix, field_component::electric_x + c)
                                    : w.entropy_increment(iz, iy, ix);
          const float64 now   = value;
          value               = weight[0] * now + weight[1] * last[c] + weight[2] * previous[c];
          previous[c]         = last[c];
          last[c]             = now;
        }
      }
    }
  }
  data.history_count = std::min(data.history_count + 1, 2);
}

/// Faraday's law from the accepted to the work state, with the electric field of the work state
/// (needs its halo, and halo_faraday_electric() at a domain boundary)
void advance_magnetic(HybridChunk& chunk, StageWorkspace& w, const PushParameters& param)
{
  const auto    range = chunk.cell_range();
  auto          data  = chunk.state();
  const float64 cdt   = param.fluid.light_speed * param.delt;
  with_corner_operator(chunk, [&](auto op) {
    for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
      for (int iy = range.Lby; iy <= range.Uby; ++iy) {
        for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
          float64 curl[num_vector_components];
          op.curl_at_corner(w.work_field_cell, iz, iy, ix, field_component::electric_x,
                            param.spacing, curl);
          for (int c = 0; c < num_vector_components; ++c) {
            const int m = field_component::magnetic_x + c;
            w.work_field_staggered(iz, iy, ix, m) =
                data.field_staggered(iz, iy, ix, m) - cdt * curl[c];
          }
        }
      }
    }
  });
}

///
/// Field that accelerates the particles: E - eta J and B at n + 1/2, from the extrapolated E and
/// the means of J and B at n (the accepted state) and n + 1 (the work state). The collisions act
/// on the particles with -eta J, which returns to them the momentum lost by the electrons.
///
void compute_push_field(HybridChunk& chunk, StageWorkspace& w, const PushParameters& param)
{
  auto          data  = chunk.state();
  const auto    range = chunk.cell_range();
  const float64 half  = 0.5 * param.eta * param.fluid.light_speed;
  with_corner_operator(chunk, [&](auto op) {
    for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
      for (int iy = range.Lby; iy <= range.Uby; ++iy) {
        for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
          for (int c = field_component::electric_x; c <= field_component::electric_z; ++c) {
            w.push_field(iz, iy, ix, c) = w.work_field_cell(iz, iy, ix, c);
          }
          for (int c = field_component::magnetic_x; c <= field_component::magnetic_z; ++c) {
            w.push_field(iz, iy, ix, c) =
                0.5 * (w.work_field_cell(iz, iy, ix, c) + data.field_cell(iz, iy, ix, c));
          }
          if (param.eta > 0) {
            float64 before[num_vector_components];
            float64 after[num_vector_components];
            op.curl_at_center(data.field_staggered, iz, iy, ix, field_component::magnetic_x,
                              param.spacing, before);
            op.curl_at_center(w.work_field_staggered, iz, iy, ix, field_component::magnetic_x,
                              param.spacing, after);
            for (int c = 0; c < num_vector_components; ++c) {
              w.push_field(iz, iy, ix, field_component::electric_x + c) -=
                  half * (before[c] + after[c]);
            }
          }
        }
      }
    }
  });
}

/// largest ratios of the time step to the stable ones of the waves and of the entropy advection
/// over the cells, from the accepted state
std::array<float64, 2> get_courant_numbers(HybridChunk& chunk, const PushParameters& param,
                                           int electric_filter)
{
  auto          data        = chunk.state();
  const auto    range       = chunk.cell_range();
  const auto    parameters  = param.fluid;
  const float64 spacing[3]  = {param.spacing.x, param.spacing.y, param.spacing.z};
  const bool    has_dim[3]  = {chunk.has_xdim(), chunk.has_ydim(), chunk.has_zdim()};
  const float64 light_speed = parameters.light_speed;
  const auto    ion_charge  = kinetic_charge_to_mass(data.particles);

  float64 min_spacing = std::numeric_limits<float64>::max();
  for (int d = 0; d < 3; ++d) {
    if (has_dim[d]) {
      min_spacing = std::min(min_spacing, spacing[d]);
    }
  }
  const engine::Ab3Stability stability(min_spacing, electric_filter);

  float64 wave_rate    = 0;
  float64 entropy_rate = 0;
  for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
    for (int iy = range.Lby; iy <= range.Uby; ++iy) {
      for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
        const float64* fluid    = &data.fluid(iz, iy, ix, 0);
        const float64* magnetic = &data.field_cell(iz, iy, ix, field_component::magnetic_x);

        const float64 electron_charge = parameters.electron_charge_to_mass;
        const float64 electron        = fluid[fluid_component::electron_density];
        float64       plasma          = electron * electron_charge * electron_charge;
        float64       density         = electron;
        float64       pressure        = fluid[fluid_component::electron_pressure];
        float64       max_ion_charge  = 0;
        for (int is = 0; is < data.num_species; ++is) {
          using namespace moment_component;
          const float64* m   = &data.moment_kinetic(iz, iy, ix, is, 0);
          const float64  rho = m[moment_component::density];
          plasma += rho * ion_charge[is] * ion_charge[is];
          density += rho;
          max_ion_charge = std::max(max_ion_charge, std::abs(ion_charge[is]));
          if (rho > 0) {
            const float64 bulk = (m[momentum_x] * m[momentum_x] + m[momentum_y] * m[momentum_y] +
                                  m[momentum_z] * m[momentum_z]) /
                                 rho;
            pressure += (m[stress_xx] + m[stress_yy] + m[stress_zz] - bulk) / 3;
          }
        }

        const float64 b2 =
            magnetic[0] * magnetic[0] + magnetic[1] * magnetic[1] + magnetic[2] * magnetic[2];
        const float64 gyration = std::sqrt(b2) / light_speed;

        engine::Ab3Stability::Plasma p;
        p.electron_gyrofrequency      = std::abs(electron_charge) * gyration;
        p.ion_gyrofrequency           = max_ion_charge * gyration;
        p.inertial_wavenumber_squared = plasma / (light_speed * light_speed);
        p.fast_speed_squared =
            density > 0 ? (b2 + parameters.adiabatic_index * pressure) / density : 0;
        p.advection_rate = 0;
        p.diffusivity    = param.eta * light_speed * light_speed;
        for (int d = 0; d < 3; ++d) {
          if (has_dim[d]) {
            p.advection_rate +=
                std::abs(fluid[fluid_component::electron_velocity_x + d]) / spacing[d];
          }
        }
        wave_rate    = std::max(wave_rate, stability.wave_rate(p));
        entropy_rate = std::max(entropy_rate, stability.entropy_rate(p));
      }
    }
  }
  return {wave_rate * param.delt, entropy_rate * param.delt};
}

///
/// Stop if the waves are not stable with the time step, and warn at the first step at which the
/// advection of the entropy is not. The latter happens in a few cells of fast electrons, which
/// leave them before the entropy grows much.
///
void check_time_step(StepContext& context, bool& warned)
{
  auto&                  services = context.services;
  const auto&            param    = context.param;
  std::array<float64, 2> courant  = {0, 0};
  StageProfile::Scope    scope(services.profile(), "phase_speed");
  for (auto& chunk : services.chunks()) {
    const auto local = get_courant_numbers(chunk, param, context.model.electric_filter);
    for (int i = 0; i < 2; ++i) {
      courant[i] = std::max(courant[i], local[i]);
    }
  }
  services.allreduce_max(courant.data(), 2);
  component::require_courant_number(param, context.step, courant[0]);

  if (courant[1] > 1 && !warned) {
    warned = true;
    if (services.is_root()) {
      std::cerr << fmt::format(
                       "warning: Hybrid time step {} exceeds the stable one of the electron "
                       "entropy at step {} where the electrons are the fastest. Use a "
                       "smaller delt if the electron pressure becomes noisy; this warning "
                       "is given once",
                       param.delt, context.step)
                << std::endl;
    }
  }
}

/// electron fluid of the work state from the ion moments, c rot B in curl_b and the entropy
void compute_electron_fluid(HybridChunk& chunk, StageWorkspace& w, const PushParameters& param)
{
  auto       data  = chunk.state();
  const auto range = chunk.cell_range();
  for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
    for (int iy = range.Lby; iy <= range.Uby; ++iy) {
      for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
        engine::electron_fluid(&data.current_kinetic(iz, iy, ix, 0), &w.curl_b(iz, iy, ix, 0),
                               w.work_entropy(iz, iy, ix, 0), param.fluid,
                               &w.work_fluid(iz, iy, ix, 0));
      }
    }
  }
}

/// electron fluid of the work state for the new moments and magnetic field, with the halos of the
/// work state
void update_electron_fluid(SchemeServices& services, const PushParameters& param)
{
  StageProfile::Scope scope(services.profile(), "field_fluid");
  for (auto& chunk : services.chunks()) {
    auto& w = chunk.workspace<StageWorkspace>();
    compute_current(chunk, w, param);
    compute_electron_fluid(chunk, w, param);
  }
  services.exchange_halo({StageWorkspace::halo_work_fluid(), StageWorkspace::halo_work_field_cell(),
                          StageWorkspace::halo_work_entropy()});
}
} // namespace

const char* HybridAb3Scheme::name() const
{
  return "ab3";
}

std::unique_ptr<Workspace> HybridAb3Scheme::create_workspace(const HybridChunk& chunk) const
{
  return make_stage_workspace(chunk);
}

void HybridAb3Scheme::initialize(StepContext& context, bool restart)
{
  auto&       services = context.services;
  const auto& param    = context.param;
  const auto& model    = context.model;

  if (model.ion_fluid) {
    throw std::invalid_argument("Hybrid scheme \"ab3\" has no ion fluid: use scheme = \"pcc2\" for "
                                "kinetic species with a charged ion fluid");
  }
  component::sort_particles(services);
  if (restart) {
    return;
  }

  // the initial state has B at the corners, the ions and the electron entropy
  component::update_kinetic_moments(services, model.num_kinetic_species, model.moment_filter);
  component::copy_state_to_work(services);
  for (auto& chunk : services.chunks()) {
    average_magnetic(chunk, chunk.workspace<StageWorkspace>());
  }
  update_electron_fluid(services, param);
  component::solve_ohm(services, param, context.step, 0, model.electric_filter, context.ohm_log);
  component::commit_work_to_state(services);
}

void HybridAb3Scheme::step(StepContext& context)
{
  auto&       services = context.services;
  const auto& param    = context.param;
  const auto& model    = context.model;

  component::require_kinetic_particles(services);
  component::copy_state_to_work(services);
  check_time_step(context, entropy_warned_);

  // electric field and entropy at n + 1/2, magnetic field at n + 1
  {
    StageProfile::Scope scope(services.profile(), "field_fluid");
    for (auto& chunk : services.chunks()) {
      auto& w = chunk.workspace<StageWorkspace>();
      if (param.eta > 0) {
        compute_current(chunk, w, param);
      }
      compute_entropy_rate(chunk, w, param);
      extrapolate(chunk, w);
      // the ghost cells are extrapolated from those of the previous steps; this changes only the
      // electric field beyond a domain boundary, which is set again before any other use
      chunk.set_boundary_halo(StageWorkspace::halo_faraday_electric());
      advance_magnetic(chunk, w, param);
    }
    services.exchange_halo({StageWorkspace::halo_work_field_staggered()});
    for (auto& chunk : services.chunks()) {
      auto& w = chunk.workspace<StageWorkspace>();
      average_magnetic(chunk, w);
      compute_push_field(chunk, w, param);
    }
    services.exchange_halo({StageWorkspace::halo_push_field()});
  }

  // particles and their moments
  component::advance_particles_once(services, param, model.num_kinetic_species,
                                    model.moment_filter);

  // electron fluid
  for (auto& chunk : services.chunks()) {
    auto&      w     = chunk.workspace<StageWorkspace>();
    const auto range = chunk.cell_range();
    for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
      for (int iy = range.Lby; iy <= range.Uby; ++iy) {
        for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
          w.work_entropy(iz, iy, ix, 0) += param.delt * w.entropy_increment(iz, iy, ix);
        }
      }
    }
  }
  update_electron_fluid(services, param);
  services.stage_completed("Field");

  component::solve_ohm(services, param, context.step, 1, model.electric_filter, context.ohm_log);
  component::commit_work_to_state(services);
}

nix::Array4D<float64> HybridAb3Scheme::get_particle_field(HybridChunk&          chunk,
                                                          const PushParameters& param,
                                                          int                   layer) const
{
  auto                  data  = chunk.state();
  nix::Array4D<float64> field = data.field_cell;
  if (param.eta > 0) {
    const auto    stride      = chunk.get_stride();
    const float64 coefficient = param.eta * param.fluid.light_speed;
    with_corner_operator(chunk, [&](auto op) {
      for (int iz = data.Lbz - layer * stride[0]; iz <= data.Ubz + layer * stride[0]; ++iz) {
        for (int iy = data.Lby - layer * stride[1]; iy <= data.Uby + layer * stride[1]; ++iy) {
          for (int ix = data.Lbx - layer * stride[2]; ix <= data.Ubx + layer * stride[2]; ++ix) {
            float64 electric[num_vector_components];
            op.curl_at_center(data.field_staggered, iz, iy, ix, field_component::magnetic_x,
                              param.spacing, electric);
            for (int c = 0; c < num_vector_components; ++c) {
              field(iz, iy, ix, field_component::electric_x + c) -= coefficient * electric[c];
            }
          }
        }
      }
    });
  }
  return field;
}
} // namespace hybrid
