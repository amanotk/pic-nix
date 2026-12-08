// -*- C++ -*-
#ifndef _HYBRID_ENGINE_MOMENT_HPP_
#define _HYBRID_ENGINE_MOMENT_HPP_

#include "interpolation.hpp"

#include "hybrid_chunk.hpp"

#include <stdexcept>

namespace hybrid::engine
{
///
/// Moments of the kinetic species at the cell centers with the second-order shape function. As in
/// pic_engine::Moment, the contribution of each particle is accumulated locally on its stencil
/// and then appended to moment_kinetic.
///
inline void deposit_moments(HybridChunk::DataContainer& data)
{
  data.moment_kinetic.fill(0);

  for (int species = 0; species < data.num_species; ++species) {
    auto& particle = *data.particles[species];
    for (int ip = 0; ip < particle.Np; ++ip) {
      const float64 position[3] = {particle.xu(ip, 0), particle.xu(ip, 1), particle.xu(ip, 2)};
      const auto    shape       = particle_shape(particle, position);

      const float64 vx                           = particle.xu(ip, 3);
      const float64 vy                           = particle.xu(ip, 4);
      const float64 vz                           = particle.xu(ip, 5);
      const float64 value[num_moment_components] = {1,       vx,      vy,      vz,      vx * vx,
                                                    vy * vy, vz * vz, vx * vy, vx * vz, vy * vz};

      // local contribution
      float64 local[3][3][3][num_moment_components];
      for (int jz = 0; jz < shape.sz; ++jz) {
        for (int jy = 0; jy < shape.sy; ++jy) {
          for (int jx = 0; jx < shape.sx; ++jx) {
            const float64 weight = particle.m * shape.wx[jx] * shape.wy[jy] * shape.wz[jz];
            for (int component = 0; component < num_moment_components; ++component) {
              local[jz][jy][jx][component] = weight * value[component];
            }
          }
        }
      }

      // append to the global array
      for (int jz = 0; jz < shape.sz; ++jz) {
        for (int jy = 0; jy < shape.sy; ++jy) {
          for (int jx = 0; jx < shape.sx; ++jx) {
            float64* moment =
                &data.moment_kinetic(shape.iz0 + jz, shape.iy0 + jy, shape.ix0 + jx, species, 0);
            for (int component = 0; component < num_moment_components; ++component) {
              moment[component] += local[jz][jy][jx][component];
            }
          }
        }
      }
    }
  }
}

inline void derive_current(HybridChunk::DataContainer& data)
{
  data.current_kinetic.fill(0);
  for (int iz = 0; iz < static_cast<int>(data.current_kinetic.shape()[0]); ++iz) {
    for (int iy = 0; iy < static_cast<int>(data.current_kinetic.shape()[1]); ++iy) {
      for (int ix = 0; ix < static_cast<int>(data.current_kinetic.shape()[2]); ++ix) {
        for (int species = 0; species < data.num_species; ++species) {
          const auto& particle = *data.particles[species];
          if (particle.m == 0) {
            throw std::invalid_argument("Hybrid current conversion requires nonzero particle mass");
          }
          const float64 charge_to_mass = particle.q / particle.m;
          for (int component = 0; component < num_current_components; ++component) {
            data.current_kinetic(iz, iy, ix, component) +=
                charge_to_mass * data.moment_kinetic(iz, iy, ix, species, component);
          }
        }
      }
    }
  }
}
} // namespace hybrid::engine

#endif
