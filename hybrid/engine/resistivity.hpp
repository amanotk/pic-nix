// -*- C++ -*-
#ifndef _HYBRID_ENGINE_RESISTIVITY_HPP_
#define _HYBRID_ENGINE_RESISTIVITY_HPP_

#include "engine/fluid_primitives.hpp"
#include "engine/mc2.hpp"
#include "hybrid.hpp"

#include "nix/array_types.hpp"

#include <array>

namespace hybrid::engine
{
///
/// Resistive electric field eta J of a cell, with J = c rot B from the cell-centered magnetic
/// field of field_cell [z, y, x, c] and its neighbors. The resistivity eta is that of Ohm's law,
/// E = eta J (the `resistivity` key divided by c^2).
///
/// The collisions that cause it exert the force density -q_s n_s eta J on the species s (ions
/// and electrons), which leaves the total momentum unchanged.
///
inline void resistive_electric(const nix::Array4D<float64>& field_cell, int iz, int iy, int ix,
                               const std::array<int, 3>& stride, const GridSpacing& spacing,
                               float64 light_speed, float64 eta,
                               float64 electric[num_vector_components])
{
  const int sz = stride[0];
  const int sy = stride[1];
  const int sx = stride[2];
  curl_magnetic(&field_cell(iz, iy, ix + sx, 0), &field_cell(iz, iy, ix - sx, 0),
                &field_cell(iz, iy + sy, ix, 0), &field_cell(iz, iy - sy, ix, 0),
                &field_cell(iz + sz, iy, ix, 0), &field_cell(iz - sz, iy, ix, 0), spacing,
                light_speed, electric);
  for (int component = 0; component < num_vector_components; ++component) {
    electric[component] *= eta;
  }
}
} // namespace hybrid::engine

#endif
