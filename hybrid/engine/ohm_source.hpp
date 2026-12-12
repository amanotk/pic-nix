// -*- C++ -*-
#ifndef _HYBRID_ENGINE_OHM_SOURCE_HPP_
#define _HYBRID_ENGINE_OHM_SOURCE_HPP_

#include "hybrid.hpp"
#include "nix/nix.hpp"

#include <cmath>

namespace hybrid::engine
{
///
/// Source of the Ohm's law equation (charge and current components) at a cell from the Ohm
/// moments moment[num_moment_components] of the cell and of its six neighbors, and the cell field
/// field[num_field_components]
///
inline void construct_ohm_source(const float64 moment[num_moment_components],
                                 const float64 field[num_field_components], float64 light_speed,
                                 float64 spacing_x, float64 spacing_y, float64 spacing_z,
                                 const float64 plus_x_plus[num_moment_components],
                                 const float64 plus_x_minus[num_moment_components],
                                 const float64 plus_y_plus[num_moment_components],
                                 const float64 plus_y_minus[num_moment_components],
                                 const float64 plus_z_plus[num_moment_components],
                                 const float64 plus_z_minus[num_moment_components],
                                 float64       result[num_ohm_source_components])
{
  const float64 reciprocal_light_speed = 1.0 / light_speed;
  const float64 rdx                    = 0.5 / spacing_x;
  const float64 rdy                    = 0.5 / spacing_y;
  const float64 rdz                    = 0.5 / spacing_z;

  const auto Bx = field[field_component::magnetic_x];
  const auto By = field[field_component::magnetic_y];
  const auto Bz = field[field_component::magnetic_z];

  result[current_component::charge] = moment[moment_component::density];
  result[current_component::current_x] =
      -(moment[moment_component::momentum_y] * Bz - moment[moment_component::momentum_z] * By) *
      reciprocal_light_speed;
  result[current_component::current_y] =
      -(moment[moment_component::momentum_z] * Bx - moment[moment_component::momentum_x] * Bz) *
      reciprocal_light_speed;
  result[current_component::current_z] =
      -(moment[moment_component::momentum_x] * By - moment[moment_component::momentum_y] * Bx) *
      reciprocal_light_speed;

  result[current_component::current_x] +=
      rdx * (plus_x_plus[moment_component::stress_xx] - plus_x_minus[moment_component::stress_xx]) +
      rdy * (plus_y_plus[moment_component::stress_xy] - plus_y_minus[moment_component::stress_xy]) +
      rdz * (plus_z_plus[moment_component::stress_xz] - plus_z_minus[moment_component::stress_xz]);
  result[current_component::current_y] +=
      rdx * (plus_x_plus[moment_component::stress_xy] - plus_x_minus[moment_component::stress_xy]) +
      rdy * (plus_y_plus[moment_component::stress_yy] - plus_y_minus[moment_component::stress_yy]) +
      rdz * (plus_z_plus[moment_component::stress_yz] - plus_z_minus[moment_component::stress_yz]);
  result[current_component::current_z] +=
      rdx * (plus_x_plus[moment_component::stress_xz] - plus_x_minus[moment_component::stress_xz]) +
      rdy * (plus_y_plus[moment_component::stress_yz] - plus_y_minus[moment_component::stress_yz]) +
      rdz * (plus_z_plus[moment_component::stress_zz] - plus_z_minus[moment_component::stress_zz]);
}
} // namespace hybrid::engine

#endif
