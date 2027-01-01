// -*- C++ -*-
#ifndef _HYBRID_ENGINE_FLUID_PRIMITIVES_HPP_
#define _HYBRID_ENGINE_FLUID_PRIMITIVES_HPP_

#include "engine/rk3.hpp"
#include "hybrid.hpp"
#include "nix/nix.hpp"

#include <cmath>
#include <stdexcept>

namespace hybrid::engine
{
///
/// Per-cell fluid relations. Like the legacy Global::primitive/conservative, they work on the
/// components of one cell passed as arrays:
///
///   fluid[num_fluid_components]          primitive variables (electron, then ion: density,
///                                        velocity, pressure)
///   field[num_field_components]          electric and magnetic fields
///   conserved[num_conserved_components]  total density, momentum and energy
///   current[num_current_components]      kinetic charge and current densities
///   electron_entropy                     p / n^gamma of the electron fluid in the cell
///
/// Inputs come first and outputs last; an output must not overlap any input.
///
struct FluidParameters {
  float64 light_speed;
  float64 adiabatic_index;
  float64 electron_charge_to_mass;
  float64 ion_charge_to_mass;
};

/// grid spacing along x, y and z
struct GridSpacing {
  float64 x;
  float64 y;
  float64 z;
};

inline void conservative(const float64          fluid[num_fluid_components],
                         const float64          field[num_field_components],
                         const FluidParameters& parameters,
                         float64                conserved[num_conserved_components])
{
  const float64* electron = &fluid[0];
  const float64* ion      = &fluid[5];
  conserved[0]            = ion[0] + electron[0];
  for (int component = 0; component < 3; ++component) {
    conserved[component + 1] = ion[0] * ion[component + 1] + electron[0] * electron[component + 1];
  }
  const float64 ion_kinetic = 0.5 * ion[0] * (ion[1] * ion[1] + ion[2] * ion[2] + ion[3] * ion[3]);
  const float64 electron_kinetic =
      0.5 * electron[0] *
      (electron[1] * electron[1] + electron[2] * electron[2] + electron[3] * electron[3]);
  const float64 magnetic = 0.5 * (field[3] * field[3] + field[4] * field[4] + field[5] * field[5]);
  conserved[4]           = ion_kinetic + electron_kinetic +
                 (ion[4] + electron[4]) / (parameters.adiabatic_index - 1.0) + magnetic;
}

inline void primitive(const float64 conserved[num_conserved_components],
                      const float64 field[num_field_components],
                      const float64 curl_b[num_vector_components],
                      const float64 current[num_current_components], float64 electron_entropy,
                      const FluidParameters& parameters, float64 fluid[num_fluid_components])
{
  constexpr float64 epsilon = 1.0e-32;
  const float64 signal = parameters.ion_charge_to_mass / (parameters.ion_charge_to_mass + epsilon);
  const float64 inverse_charge_difference =
      1.0 / (parameters.ion_charge_to_mass - parameters.electron_charge_to_mass);
  float64* electron = &fluid[0];
  float64* ion      = &fluid[5];
  electron[0] =
      (current[0] + parameters.ion_charge_to_mass * conserved[0]) * inverse_charge_difference;
  ion[0]                                 = (conserved[0] - electron[0]) * signal;
  const float64 inverse_electron_density = 1.0 / (electron[0] + epsilon);
  const float64 inverse_ion_density      = (1.0 / (ion[0] + epsilon)) * signal;
  for (int component = 0; component < 3; ++component) {
    electron[component + 1] = (current[component + 1] - curl_b[component] +
                               parameters.ion_charge_to_mass * conserved[component + 1]) *
                              inverse_charge_difference * inverse_electron_density;
    ion[component + 1] =
        (conserved[component + 1] - electron[0] * electron[component + 1]) * inverse_ion_density;
  }
  const float64 ion_kinetic = 0.5 * ion[0] * (ion[1] * ion[1] + ion[2] * ion[2] + ion[3] * ion[3]);
  const float64 electron_kinetic =
      0.5 * electron[0] *
      (electron[1] * electron[1] + electron[2] * electron[2] + electron[3] * electron[3]);
  const float64 magnetic = 0.5 * (field[3] * field[3] + field[4] * field[4] + field[5] * field[5]);
  const float64 pressure = (conserved[4] - ion_kinetic - electron_kinetic - magnetic) *
                           (parameters.adiabatic_index - 1.0);
  electron[4] = electron_entropy * std::pow(electron[0], parameters.adiabatic_index);
  ion[4]      = pressure - electron[4];
}

///
/// Electron fluid without an ion fluid: the density from quasi-neutrality with the kinetic charge
/// density, the velocity from the total current curl_b = c rot B, and the pressure from the
/// entropy. The components of the ion fluid are set to zero.
///
inline void electron_fluid(const float64 current[num_current_components],
                           const float64 curl_b[num_vector_components], float64 electron_entropy,
                           const FluidParameters& parameters, float64 fluid[num_fluid_components])
{
  constexpr float64 epsilon         = 1.0e-32;
  const float64     charge_to_mass  = parameters.electron_charge_to_mass;
  const float64     density         = -current[current_component::charge] / charge_to_mass;
  const float64     inverse_density = 1.0 / (density + epsilon);

  fluid[fluid_component::electron_density] = density;
  for (int c = 0; c < num_vector_components; ++c) {
    fluid[fluid_component::electron_velocity_x + c] =
        (curl_b[c] - current[current_component::current_x + c]) / charge_to_mass * inverse_density;
  }
  fluid[fluid_component::electron_pressure] =
      electron_entropy * std::pow(density, parameters.adiabatic_index);
  for (int c = fluid_component::ion_density; c <= fluid_component::ion_pressure; ++c) {
    fluid[c] = 0;
  }
}

/// Lorentz force and electric work of the kinetic current, times the time step
inline void fluid_rhs(float64 time_step, const float64 field[num_field_components],
                      const float64          current[num_current_components],
                      const FluidParameters& parameters, float64 rhs[num_conserved_components])
{
  const float64 charge                 = -current[0] * time_step;
  const float64 jx                     = -current[1] * time_step;
  const float64 jy                     = -current[2] * time_step;
  const float64 jz                     = -current[3] * time_step;
  const float64 bx                     = field[3];
  const float64 by                     = field[4];
  const float64 bz                     = field[5];
  const float64 reciprocal_light_speed = 1.0 / parameters.light_speed;
  rhs[0]                               = 0;
  rhs[1] = charge * field[0] + (jy * bz - jz * by) * reciprocal_light_speed;
  rhs[2] = charge * field[1] + (jz * bx - jx * bz) * reciprocal_light_speed;
  rhs[3] = charge * field[2] + (jx * by - jy * bx) * reciprocal_light_speed;
  rhs[4] = jx * field[0] + jy * field[1] + jz * field[2];
}

///
/// Conservative update of the PCC2 integrator:
///
///   u = baseline - div F + rhs
///
/// The fluxes and the right-hand side already include the time step.
///
inline void advance_conserved_fluid(const float64      baseline[num_conserved_components],
                                    const float64      flux_x_minus[num_conserved_components],
                                    const float64      flux_x_plus[num_conserved_components],
                                    const float64      flux_y_minus[num_conserved_components],
                                    const float64      flux_y_plus[num_conserved_components],
                                    const float64      flux_z_minus[num_conserved_components],
                                    const float64      flux_z_plus[num_conserved_components],
                                    const float64      rhs[num_conserved_components],
                                    const GridSpacing& spacing,
                                    float64            result[num_conserved_components])
{
  for (int component = 0; component < num_conserved_components; ++component) {
    result[component] =
        baseline[component] + (flux_x_minus[component] - flux_x_plus[component]) / spacing.x +
        (flux_y_minus[component] - flux_y_plus[component]) / spacing.y +
        (flux_z_minus[component] - flux_z_plus[component]) / spacing.z + rhs[component];
  }
}

///
/// One stage of the TVD RK3 update of the conservative variables (legacy RK3::push_substep):
///
///   u = c0 * u(n) + c1 * u + c2 * (-div F + rhs)
///
/// The fluxes and the right-hand side already include the time step.
///
inline void advance_conserved_fluid_rk3(const float64      initial[num_conserved_components],
                                        const float64      current[num_conserved_components],
                                        const float64      flux_x_minus[num_conserved_components],
                                        const float64      flux_x_plus[num_conserved_components],
                                        const float64      flux_y_minus[num_conserved_components],
                                        const float64      flux_y_plus[num_conserved_components],
                                        const float64      flux_z_minus[num_conserved_components],
                                        const float64      flux_z_plus[num_conserved_components],
                                        const float64      rhs[num_conserved_components],
                                        const GridSpacing& spacing,
                                        const Rk3Coefficients& coefficients,
                                        float64                result[num_conserved_components])
{
  const float64 dtx = 1 / spacing.x;
  const float64 dty = 1 / spacing.y;
  const float64 dtz = 1 / spacing.z;
  for (int component = 0; component < num_conserved_components; ++component) {
    result[component] =
        coefficients.initial * initial[component] + coefficients.current * current[component] +
        coefficients.increment * ((dtx * (flux_x_minus[component] - flux_x_plus[component]) +
                                   dty * (flux_y_minus[component] - flux_y_plus[component]) +
                                   dtz * (flux_z_minus[component] - flux_z_plus[component])) +
                                  rhs[component]);
  }
}

/// flux of the conservative variables along direction (0 = x, 1 = y, 2 = z)
inline void physical_flux(int direction, const float64 fluid[num_fluid_components],
                          const float64          field[num_field_components],
                          const FluidParameters& parameters, float64 flux[num_conserved_components])
{
  if (direction < 0 || direction >= num_vector_components) {
    throw std::out_of_range("Hybrid fluid flux direction must be 0, 1, or 2");
  }
  const float64* electron             = &fluid[0];
  const float64* ion                  = &fluid[5];
  const int      normal_velocity      = direction + 1;
  const float64  ion_mass_flux        = ion[0] * ion[normal_velocity];
  const float64  electron_mass_flux   = electron[0] * electron[normal_velocity];
  const float64  ion_specific_kinetic = 0.5 * (ion[1] * ion[1] + ion[2] * ion[2] + ion[3] * ion[3]);
  const float64  electron_specific_kinetic =
      0.5 * (electron[1] * electron[1] + electron[2] * electron[2] + electron[3] * electron[3]);
  const float64* magnetic = &field[3];
  const float64  magnetic_energy =
      0.5 * (magnetic[0] * magnetic[0] + magnetic[1] * magnetic[1] + magnetic[2] * magnetic[2]);
  const float64 total_pressure = magnetic_energy + ion[4] + electron[4];
  const float64 poynting[3]    = {
      field[1] * field[5] - field[2] * field[4],
      field[2] * field[3] - field[0] * field[5],
      field[0] * field[4] - field[1] * field[3],
  };

  flux[0] = ion_mass_flux + electron_mass_flux;
  for (int component = 0; component < 3; ++component) {
    const float64 pressure = component == direction ? total_pressure : 0;
    const float64 stress   = magnetic[direction] * magnetic[component];
    flux[component + 1]    = ion_mass_flux * ion[component + 1] +
                          electron_mass_flux * electron[component + 1] + pressure - stress;
  }
  flux[4] = ion_mass_flux * ion_specific_kinetic + electron_mass_flux * electron_specific_kinetic +
            parameters.adiabatic_index / (parameters.adiabatic_index - 1.0) *
                (ion[4] * ion[normal_velocity] + electron[4] * electron[normal_velocity]) +
            parameters.light_speed * poynting[direction];
}
} // namespace hybrid::engine

#endif
