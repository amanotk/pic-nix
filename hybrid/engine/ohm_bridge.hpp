// -*- C++ -*-
#ifndef _HYBRID_ENGINE_OHM_BRIDGE_HPP_
#define _HYBRID_ENGINE_OHM_BRIDGE_HPP_

#include "engine/fluid_primitives.hpp"
#include "engine/ohm_source.hpp"
#include "engine/ssor2.hpp"

#include <stdexcept>

namespace hybrid::engine
{
/// Ohm moments moment[num_moment_components] of the two fluids of fluid[num_fluid_components]
inline void fluid_to_moment(const float64 fluid[num_fluid_components], float64 ion_charge_to_mass,
                            float64 electron_charge_to_mass, float64 moment[num_moment_components])
{
  const float64* e                = &fluid[0];
  const float64* i                = &fluid[5];
  const float64  ion_linear       = nix::math::pi4 * ion_charge_to_mass;
  const float64  electron_linear  = nix::math::pi4 * electron_charge_to_mass;
  const float64  ion_squared      = ion_linear * ion_charge_to_mass;
  const float64  electron_squared = electron_linear * electron_charge_to_mass;
  moment[0]                       = electron_squared * e[0] + ion_squared * i[0];
  moment[1]                       = electron_squared * e[0] * e[1] + ion_squared * i[0] * i[1];
  moment[2]                       = electron_squared * e[0] * e[2] + ion_squared * i[0] * i[2];
  moment[3]                       = electron_squared * e[0] * e[3] + ion_squared * i[0] * i[3];
  moment[4] =
      electron_linear * (e[0] * e[1] * e[1] + e[4]) + ion_linear * (i[0] * i[1] * i[1] + i[4]);
  moment[5] =
      electron_linear * (e[0] * e[2] * e[2] + e[4]) + ion_linear * (i[0] * i[2] * i[2] + i[4]);
  moment[6] =
      electron_linear * (e[0] * e[3] * e[3] + e[4]) + ion_linear * (i[0] * i[3] * i[3] + i[4]);
  moment[7] = electron_linear * e[0] * e[1] * e[2] + ion_linear * i[0] * i[1] * i[2];
  moment[8] = electron_linear * e[0] * e[1] * e[3] + ion_linear * i[0] * i[1] * i[3];
  moment[9] = electron_linear * e[0] * e[2] * e[3] + ion_linear * i[0] * i[2] * i[3];
}

/// add the Ohm moments of the two fluids to ohm_moment[num_moment_components]
inline void accumulate_fluid_moment(const float64 fluid[num_fluid_components],
                                    float64 ion_charge_to_mass, float64 electron_charge_to_mass,
                                    float64 ohm_moment[num_moment_components])
{
  float64 m[num_moment_components];
  fluid_to_moment(fluid, ion_charge_to_mass, electron_charge_to_mass, m);
  for (int component = 0; component < num_moment_components; ++component) {
    ohm_moment[component] += m[component];
  }
}

///
/// add the Ohm moments of the kinetic species to ohm_moment[num_moment_components]:
/// moment[num_species * num_moment_components] holds the moments of each species in the cell, and
/// charge_to_mass[num_species] their charge-to-mass ratios
///
inline void accumulate_kinetic_moments(int num_species, const float64* moment,
                                       const float64* charge_to_mass,
                                       float64        ohm_moment[num_moment_components])
{
  for (int species = 0; species < num_species; ++species) {
    const float64 linear  = nix::math::pi4 * charge_to_mass[species];
    const float64 squared = linear * charge_to_mass[species];
    for (int component = 0; component < num_moment_components; ++component) {
      const float64 weight = component <= moment_component::momentum_z ? squared : linear;
      ohm_moment[component] += weight * moment[species * num_moment_components + component];
    }
  }
}

inline OhmSolveStats solve_ssor2_electric(nix::Array4D<float64>& field_cell,
                                          nix::Array4D<float64>& ohm_source, int Lbx, int Ubx,
                                          int Lby, int Uby, int Lbz, int Ubz, float64 light_speed,
                                          float64 spacing_x, float64 spacing_y, float64 spacing_z,
                                          int max_iterations, float64 tolerance)
{
  Ssor2Workspace workspace = {field_cell, ohm_source, Lbx, Ubx, Lby, Uby, Lbz, Ubz};
  const auto     coeff = compute_ssor2_coefficients(light_speed, spacing_x, spacing_y, spacing_z);
  const Ssor2Config config{max_iterations, tolerance};
  return solve_ssor2(workspace, coeff, config);
}
} // namespace hybrid::engine

#endif
