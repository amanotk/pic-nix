// -*- C++ -*-
#ifndef _HYBRID_ENGINE_PHASESPEED_HPP_
#define _HYBRID_ENGINE_PHASESPEED_HPP_

#include "engine/fluid_primitives.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace hybrid::engine
{
///
/// Phase speeds of one cell (legacy PhaseSpeed). The result phase[num_phase_directions *
/// num_phase_branches] holds, for each direction d, the maximum signal speed in the positive and
/// negative directions (phase[3 d], phase[3 d + 1]) and the fast-mode speed in the rest frame
/// (phase[3 d + 2]). The fluid and field arrays are those of engine/fluid_primitives.hpp.
///
struct PhaseSpeedParameters {
  float64 light_speed;
  float64 adiabatic_index;
  float64 ion_charge_to_mass;
  float64 electron_charge_to_mass;
  float64 spacing_x;
  float64 spacing_y;
  float64 spacing_z;
  int     max_iterations = 20;
  float64 tolerance      = 1.0e-4;
};

inline std::array<float64, num_phase_directions>
nyquist_wavenumber_squared(const PhaseSpeedParameters& parameters)
{
  std::array<float64, num_phase_directions> result = {nix::math::pi / parameters.spacing_x,
                                                      nix::math::pi / parameters.spacing_y,
                                                      nix::math::pi / parameters.spacing_z};
  for (auto& value : result) {
    value *= value;
  }
  return result;
}

inline float64 phase_cubic(const float64 x, const std::array<float64, 4>& c)
{
  return x * (x * (x * c[0] + c[1]) + c[2]) + c[3];
}

inline float64 phase_cubic_first_derivative(const float64 x, const std::array<float64, 4>& c)
{
  return x * (3 * x * c[0] + 2 * c[1]) + c[2];
}

inline float64 phase_cubic_second_derivative_legacy(const float64                 x,
                                                    const std::array<float64, 4>& c)
{
  return x * 6 * c[0] + c[1];
}

inline float64 solve_phase_cubic(const float64 k2, const float64 ct2, const float64 beta,
                                 const float64 electron_ion_ratio, const float64 x0,
                                 const PhaseSpeedParameters& parameters)
{
  const float64                p = 1 + electron_ion_ratio * k2;
  const std::array<float64, 4> c = {
      p * p,
      -(1 + (1 + k2) * ct2 + electron_ion_ratio * (1 + (electron_ion_ratio - 1) * ct2) * k2 +
        beta * p * p),
      ct2 * (1 + 2 * beta + (1 + electron_ion_ratio * electron_ion_ratio) * beta * k2),
      -beta * ct2 * ct2};

  const float64 maximum = (-c[1] + std::sqrt(c[1] * c[1] - 3 * c[0] * c[2])) / (3 * c[0]);
  float64       x       = std::max(maximum * 1.001, x0);
  for (int iteration = 1; iteration <= parameters.max_iterations; ++iteration) {
    const float64 ff = phase_cubic(x, c);
    const float64 gg = phase_cubic_first_derivative(x, c);
    const float64 hh = phase_cubic_second_derivative_legacy(x, c);
    const float64 dx = -2 * ff * gg / (2 * gg * gg - ff * hh);
    x += dx;
    if (std::abs(dx / x) < parameters.tolerance) {
      break;
    }
  }
  return x;
}

inline void rest_frame_phase_speed(const float64               fluid[num_fluid_components],
                                   const float64               field[num_field_components],
                                   const PhaseSpeedParameters& parameters,
                                   float64 phase[num_phase_directions * num_phase_branches])
{
  const auto    kn  = nyquist_wavenumber_squared(parameters);
  const float64 cc  = parameters.light_speed * parameters.light_speed;
  const float64 wpi = fluid[fluid_component::ion_density] * parameters.ion_charge_to_mass *
                      parameters.ion_charge_to_mass * nix::math::pi4;
  const float64 wpe = fluid[fluid_component::electron_density] *
                      parameters.electron_charge_to_mass * parameters.electron_charge_to_mass *
                      nix::math::pi4;
  const float64 ro = fluid[fluid_component::electron_density] + fluid[fluid_component::ion_density];
  const float64 pr =
      fluid[fluid_component::electron_pressure] + fluid[fluid_component::ion_pressure];
  const float64  rki      = cc / wpi;
  const float64  mei      = wpi / wpe;
  const float64* magnetic = &field[field_component::magnetic_x];

  const float64 b2 =
      magnetic[0] * magnetic[0] + magnetic[1] * magnetic[1] + magnetic[2] * magnetic[2] + 1.0e-30;
  const float64 va2  = b2 * (1.0 / nix::math::pi4) / ro;
  const float64 vs2  = parameters.adiabatic_index * pr / ro;
  const float64 beta = vs2 / va2;

  std::fill_n(phase, num_phase_directions * num_phase_branches, 0.0);
  for (int direction = 0; direction < num_phase_directions; ++direction) {
    const float64 ct2  = magnetic[direction] * magnetic[direction] / b2;
    const float64 k2   = kn[direction] * rki;
    const float64 root = solve_phase_cubic(
        k2, ct2, beta, mei, phase[3 * direction + 2] * phase[3 * direction + 2] / va2, parameters);
    phase[3 * direction + 2] = std::sqrt(root * va2);
  }
}

/// phase speeds of the fluid plasma
inline void default_phase_speed(const float64               fluid[num_fluid_components],
                                const float64               field[num_field_components],
                                const PhaseSpeedParameters& parameters,
                                float64 phase[num_phase_directions * num_phase_branches])
{
  rest_frame_phase_speed(fluid, field, parameters, phase);
  const auto    kn  = nyquist_wavenumber_squared(parameters);
  const float64 cc  = parameters.light_speed * parameters.light_speed;
  const float64 wpe = fluid[fluid_component::electron_density] *
                      parameters.electron_charge_to_mass * parameters.electron_charge_to_mass *
                      nix::math::pi4;
  const float64 rke = cc / wpe;
  for (int direction = 0; direction < num_phase_directions; ++direction) {
    const int     index = 3 * direction;
    const float64 speed = phase[index + 2];
    const float64 ve    = fluid[fluid_component::electron_velocity_x + direction];
    const float64 vi    = fluid[fluid_component::ion_velocity_x + direction];
    const float64 psmax = std::max({ve + speed, vi + speed, 0.0});
    const float64 psmin = -std::min({ve - speed, vi - speed, 0.0});
    phase[index]        = psmax;
    phase[index + 1]    = psmin;
    if (kn[direction] * rke > 1.0) {
      const float64 symmetric = std::max(psmax, psmin);
      phase[index]            = symmetric;
      phase[index + 1]        = symmetric;
    }
  }
}

///
/// phase speeds of the fluid plasma with kinetic species: moment[num_species *
/// num_moment_components] holds the moments of each species in the cell, and
/// charge_to_mass[num_species] their charge-to-mass ratios
///
inline void default_phase_speed(const float64 fluid[num_fluid_components],
                                const float64 field[num_field_components], int num_species,
                                const float64* moment, const float64* charge_to_mass,
                                const PhaseSpeedParameters& parameters,
                                float64 phase[num_phase_directions * num_phase_branches])
{
  const auto    kn  = nyquist_wavenumber_squared(parameters);
  const float64 cc  = parameters.light_speed * parameters.light_speed;
  float64       wpi = fluid[fluid_component::ion_density] * parameters.ion_charge_to_mass *
                parameters.ion_charge_to_mass * nix::math::pi4;
  float64 wpe = fluid[fluid_component::electron_density] * parameters.electron_charge_to_mass *
                parameters.electron_charge_to_mass * nix::math::pi4;
  float64 ro = fluid[fluid_component::electron_density] + fluid[fluid_component::ion_density];
  float64 pr = fluid[fluid_component::electron_pressure] + fluid[fluid_component::ion_pressure];
  float64 electron_velocity[num_vector_components] = {
      fluid[fluid_component::electron_velocity_x] * wpe,
      fluid[fluid_component::electron_velocity_y] * wpe,
      fluid[fluid_component::electron_velocity_z] * wpe};
  float64 ion_velocity[num_vector_components] = {fluid[fluid_component::ion_velocity_x] * wpi,
                                                 fluid[fluid_component::ion_velocity_y] * wpi,
                                                 fluid[fluid_component::ion_velocity_z] * wpi};
  for (int species = 0; species < num_species; ++species) {
    const float64* m                      = &moment[species * num_moment_components];
    const float64  qm                     = charge_to_mass[species];
    const float64  charge_to_mass_squared = nix::math::pi4 * qm * qm;
    const float64  plasma_frequency       = m[moment_component::density] * charge_to_mass_squared;
    ro += m[moment_component::density];
    pr += (m[moment_component::stress_xx] + m[moment_component::stress_yy] +
           m[moment_component::stress_zz]) /
          3.0;
    float64* velocity_sum = qm < 0 ? electron_velocity : ion_velocity;
    float64& frequency    = qm < 0 ? wpe : wpi;
    frequency += plasma_frequency;
    velocity_sum[0] += m[moment_component::momentum_x] * charge_to_mass_squared;
    velocity_sum[1] += m[moment_component::momentum_y] * charge_to_mass_squared;
    velocity_sum[2] += m[moment_component::momentum_z] * charge_to_mass_squared;
  }
  for (int component = 0; component < num_vector_components; ++component) {
    electron_velocity[component] /= wpe;
    ion_velocity[component] /= wpi;
  }

  const float64  rki      = cc / wpi;
  const float64  mei      = wpi / wpe;
  const float64* magnetic = &field[field_component::magnetic_x];
  const float64  b2 =
      magnetic[0] * magnetic[0] + magnetic[1] * magnetic[1] + magnetic[2] * magnetic[2] + 1.0e-30;
  const float64 va2  = b2 * (1.0 / nix::math::pi4) / ro;
  const float64 vs2  = parameters.adiabatic_index * pr / ro;
  const float64 beta = vs2 / va2;

  std::fill_n(phase, num_phase_directions * num_phase_branches, 0.0);
  for (int direction = 0; direction < num_phase_directions; ++direction) {
    const int     index = 3 * direction;
    const float64 root =
        solve_phase_cubic(kn[direction] * rki, magnetic[direction] * magnetic[direction] / b2, beta,
                          mei, 0, parameters);
    phase[index + 2]    = std::sqrt(root * va2);
    const float64 speed = phase[index + 2];
    phase[index] =
        std::max({electron_velocity[direction] + speed, ion_velocity[direction] + speed, 0.0});
    phase[index + 1] =
        -std::min({electron_velocity[direction] - speed, ion_velocity[direction] - speed, 0.0});
  }
}

} // namespace hybrid::engine

#endif
