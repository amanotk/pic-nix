// -*- C++ -*-
#ifndef _HYBRID_ENGINE_FILTER_HPP_
#define _HYBRID_ENGINE_FILTER_HPP_

#include "hybrid.hpp"

#include "nix/array_types.hpp"

#include <array>

namespace hybrid::engine
{
///
/// One pass of the 1-2-1 binomial filter on the kinetic moments. The filter acts only along
/// the active dimensions (the chunk's has_zdim(), has_ydim(), has_xdim()).
///
inline void filter_moments_once(nix::Array5D<float64>& moment, nix::Array3D<float64>& scratch,
                                const CellRange& range, bool active_z, bool active_y, bool active_x)
{
  constexpr std::array<float64, 3> coefficient = {0.25, 0.5, 0.25};

  const int num_species = static_cast<int>(moment.shape()[3]);
  for (int species = 0; species < num_species; ++species) {
    for (int component = 0; component < num_moment_components; ++component) {
      for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
        for (int iy = range.Lby; iy <= range.Uby; ++iy) {
          for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
            float64 value = 0;
            for (int dx = active_x ? -1 : 0; dx <= (active_x ? 1 : 0); ++dx) {
              for (int dy = active_y ? -1 : 0; dy <= (active_y ? 1 : 0); ++dy) {
                for (int dz = active_z ? -1 : 0; dz <= (active_z ? 1 : 0); ++dz) {
                  const float64 weight_z = active_z ? coefficient[dz + 1] : 1;
                  const float64 weight_y = active_y ? coefficient[dy + 1] : 1;
                  const float64 weight_x = active_x ? coefficient[dx + 1] : 1;
                  value += weight_z * weight_y * weight_x *
                           moment(iz + dz, iy + dy, ix + dx, species, component);
                }
              }
            }
            scratch(iz, iy, ix) = value;
          }
        }
      }
      for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
        for (int iy = range.Lby; iy <= range.Uby; ++iy) {
          for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
            moment(iz, iy, ix, species, component) = scratch(iz, iy, ix);
          }
        }
      }
    }
  }
}

///
/// One pass of the 1-2-1 binomial filter on the electric field of the work state, along the
/// active dimensions only.
///
inline void filter_electric_once(nix::Array4D<float64>& field, nix::Array3D<float64>& scratch,
                                 const CellRange& range, bool active_z, bool active_y,
                                 bool active_x)
{
  constexpr std::array<float64, 3> coefficient = {0.25, 0.5, 0.25};

  for (int component = field_component::electric_x; component <= field_component::electric_z;
       ++component) {
    for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
      for (int iy = range.Lby; iy <= range.Uby; ++iy) {
        for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
          float64 value = 0;
          for (int dz = active_z ? -1 : 0; dz <= (active_z ? 1 : 0); ++dz) {
            for (int dy = active_y ? -1 : 0; dy <= (active_y ? 1 : 0); ++dy) {
              for (int dx = active_x ? -1 : 0; dx <= (active_x ? 1 : 0); ++dx) {
                const float64 weight_z = active_z ? coefficient[dz + 1] : 1;
                const float64 weight_y = active_y ? coefficient[dy + 1] : 1;
                const float64 weight_x = active_x ? coefficient[dx + 1] : 1;
                value +=
                    weight_z * weight_y * weight_x * field(iz + dz, iy + dy, ix + dx, component);
              }
            }
          }
          scratch(iz, iy, ix) = value;
        }
      }
    }
    for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
      for (int iy = range.Lby; iy <= range.Uby; ++iy) {
        for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
          field(iz, iy, ix, component) = scratch(iz, iy, ix);
        }
      }
    }
  }
}
} // namespace hybrid::engine

#endif
