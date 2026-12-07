// -*- C++ -*-
#ifndef _HYBRID_ENGINE_FIELD_HPP_
#define _HYBRID_ENGINE_FIELD_HPP_

#include "hybrid.hpp"
#include "nix/nix.hpp"

#include <stdexcept>

namespace hybrid::engine
{
struct GridSpacing {
  float64 x;
  float64 y;
  float64 z;
};

inline float64 magnetic_cell_to_face(int component, float64 cell, float64 forward_cell)
{
  if (component < field_component::magnetic_x || component > field_component::magnetic_z) {
    throw std::out_of_range("Hybrid magnetic interpolation component must be Bx, By, or Bz");
  }
  return 0.5 * (cell + forward_cell);
}

inline float64 magnetic_face_to_cell(int component, float64 face, float64 backward_face)
{
  if (component < field_component::magnetic_x || component > field_component::magnetic_z) {
    throw std::out_of_range("Hybrid magnetic interpolation component must be Bx, By, or Bz");
  }
  return 0.5 * (face + backward_face);
}

inline float64 edge_electric_average(float64 value00, float64 value01, float64 value10,
                                     float64 value11)
{
  return 0.25 * (value00 + value01 + value10 + value11);
}

/// c * rot(B) / (4 pi) at a cell from the cell fields of its six neighbors
inline void curl_magnetic(const float64 x_plus[num_field_components],
                          const float64 x_minus[num_field_components],
                          const float64 y_plus[num_field_components],
                          const float64 y_minus[num_field_components],
                          const float64 z_plus[num_field_components],
                          const float64 z_minus[num_field_components], const GridSpacing& spacing,
                          float64 light_speed, float64 curl[num_vector_components])
{
  const float64 cdx = 0.5 * light_speed / spacing.x / nix::math::pi4;
  const float64 cdy = 0.5 * light_speed / spacing.y / nix::math::pi4;
  const float64 cdz = 0.5 * light_speed / spacing.z / nix::math::pi4;
  curl[0] = cdy * (y_plus[field_component::magnetic_z] - y_minus[field_component::magnetic_z]) -
            cdz * (z_plus[field_component::magnetic_y] - z_minus[field_component::magnetic_y]);
  curl[1] = cdz * (z_plus[field_component::magnetic_x] - z_minus[field_component::magnetic_x]) -
            cdx * (x_plus[field_component::magnetic_z] - x_minus[field_component::magnetic_z]);
  curl[2] = cdx * (x_plus[field_component::magnetic_y] - x_minus[field_component::magnetic_y]) -
            cdy * (y_plus[field_component::magnetic_x] - y_minus[field_component::magnetic_x]);
}

/// constrained-transport update of the face magnetic field from the edge electric field
inline void constrained_transport_magnetic(const float64 baseline[num_field_components],
                                           const float64 edge_electric[num_field_components],
                                           const float64 x_minus_electric[num_field_components],
                                           const float64 y_minus_electric[num_field_components],
                                           const float64 z_minus_electric[num_field_components],
                                           const GridSpacing& spacing, float64 light_speed,
                                           float64 time_step,
                                           float64 magnetic[num_vector_components])
{
  const float64 cdtx = light_speed * time_step / spacing.x;
  const float64 cdty = light_speed * time_step / spacing.y;
  const float64 cdtz = light_speed * time_step / spacing.z;
  magnetic[0]        = baseline[field_component::magnetic_x] -
                cdty * (edge_electric[field_component::electric_z] -
                        y_minus_electric[field_component::electric_z]) +
                cdtz * (edge_electric[field_component::electric_y] -
                        z_minus_electric[field_component::electric_y]);
  magnetic[1] = baseline[field_component::magnetic_y] -
                cdtz * (edge_electric[field_component::electric_x] -
                        z_minus_electric[field_component::electric_x]) +
                cdtx * (edge_electric[field_component::electric_z] -
                        x_minus_electric[field_component::electric_z]);
  magnetic[2] = baseline[field_component::magnetic_z] -
                cdtx * (edge_electric[field_component::electric_y] -
                        x_minus_electric[field_component::electric_y]) +
                cdty * (edge_electric[field_component::electric_x] -
                        y_minus_electric[field_component::electric_x]);
}
} // namespace hybrid::engine

#endif
