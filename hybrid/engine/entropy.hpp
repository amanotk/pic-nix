// -*- C++ -*-
#ifndef _HYBRID_ENGINE_ENTROPY_HPP_
#define _HYBRID_ENGINE_ENTROPY_HPP_

#include "engine/fluid_primitives.hpp"
#include "engine/mc2.hpp"
#include "hybrid.hpp"

#include "nix/array_types.hpp"

#include <array>

namespace hybrid::engine
{
///
/// Change of the electron entropy K_e = p_e / rho_e^gamma of a cell over one time step of
///
///   dK_e/dt + u_e . grad K_e = 0
///
/// with the MC2-reconstructed K_e of the upwind cell at each face and the electron velocity there.
/// Only differences from K_e of the cell enter, so that a uniform K_e does not change at all.
///
/// entropy [z, y, x, 1] needs two ghost cells and the velocity of fluid [z, y, x, c] one along
/// each dimension with extent; stride (z, y, x) is the neighbor offset, 0 without extent.
///
inline float64 entropy_increment(const nix::Array4D<float64>& entropy,
                                 const nix::Array4D<float64>& fluid, int iz, int iy, int ix,
                                 const std::array<int, 3>& stride, const GridSpacing& spacing,
                                 float64 time_step)
{
  const float64 center    = entropy(iz, iy, ix, 0);
  const float64 width[3]  = {spacing.x, spacing.y, spacing.z};
  float64       increment = 0;
  for (int direction = 0; direction < num_vector_components; ++direction) {
    const int step = stride[2 - direction];
    const int dz   = direction == 2 ? step : 0;
    const int dy   = direction == 1 ? step : 0;
    const int dx   = direction == 0 ? step : 0;
    const int v    = fluid_component::electron_velocity_x + direction;

    const float64 u_lower = 0.5 * (fluid(iz - dz, iy - dy, ix - dx, v) + fluid(iz, iy, ix, v));
    const float64 u_upper = 0.5 * (fluid(iz, iy, ix, v) + fluid(iz + dz, iy + dy, ix + dx, v));
    const auto    lower =
        mc2_face_pair(entropy, direction, iz - dz, iy - dy, ix - dx, 0, step); // {below, above}
    const auto upper = mc2_face_pair(entropy, direction, iz, iy, ix, 0, step);

    increment -= time_step / width[direction] *
                 (u_upper * ((u_upper > 0 ? upper[0] : upper[1]) - center) -
                  u_lower * ((u_lower > 0 ? lower[0] : lower[1]) - center));
  }
  return increment;
}
} // namespace hybrid::engine

#endif
