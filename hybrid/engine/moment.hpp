// -*- C++ -*-
#ifndef _HYBRID_ENGINE_MOMENT_HPP_
#define _HYBRID_ENGINE_MOMENT_HPP_

#include "interpolation.hpp"
#include "sorted_cell.hpp"

#include <stdexcept>

namespace hybrid::engine
{
/// add the moments of the particle xu to the array of a species starting at base
template <int Order, bool HasZ, bool HasY, bool HasX, typename Stride>
inline void deposit_particle(const nix::XtensorParticle& particle, const float64* xu, float64* base,
                             const Stride& stride)
{
  using Shape               = ParticleShape<Order, HasZ, HasY, HasX>;
  const auto    particle_m  = particle.m;
  const float64 position[3] = {xu[0], xu[1], xu[2]};
  const Shape   shape(particle, position);

  const float64 vx                           = xu[3];
  const float64 vy                           = xu[4];
  const float64 vz                           = xu[5];
  const float64 value[num_moment_components] = {1,       vx,      vy,      vz,      vx * vx,
                                                vy * vy, vz * vz, vx * vy, vy * vz, vx * vz};

  float64* origin = base + shape.iz0 * stride[0] + shape.iy0 * stride[1] + shape.ix0 * stride[2];
  for (int jz = 0; jz < Shape::sz; ++jz) {
    for (int jy = 0; jy < Shape::sy; ++jy) {
      for (int jx = 0; jx < Shape::sx; ++jx) {
        const float64 weight = particle_m * shape.wx[jx] * shape.wy[jy] * shape.wz[jz];
        float64*      cell   = origin + jz * stride[0] + jy * stride[1] + jx * stride[2];
        for (int component = 0; component < num_moment_components; ++component) {
          cell[component] += weight * value[component];
        }
      }
    }
  }
}

///
/// Moments of one kinetic species at the cell centers, with the stencil fixed at compile time by
/// the order of the shape function and the dimensions with extent. The particles have been sorted
/// by cell before their last displacement. The contribution of each particle is added to
/// moment_kinetic[z, y, x, species, ...].
///
template <int Order, bool HasZ, bool HasY, bool HasX>
void deposit_species(nix::XtensorParticle& particle, nix::Array5D<float64>& moment, int species)
{
  using nix::simd_f64;
  using Cell = SortedCell<Order, HasZ, HasY, HasX>;

  const auto& stride = moment.strides();
  float64*    base   = moment.data() + species * stride[3];

  // moments of the cell per mass of the particles, for each lane
  simd_f64   sum[Cell::sz][Cell::sy][Cell::sx][num_moment_components];
  const auto for_each_sum = [&](auto&& function) {
    for (int jz = 0; jz < Cell::sz; ++jz) {
      for (int jy = 0; jy < Cell::sy; ++jy) {
        for (int jx = 0; jx < Cell::sx; ++jx) {
          function(jz, jy, jx, sum[jz][jy][jx]);
        }
      }
    }
  };
  const auto clear = [](int, int, int, simd_f64* value) {
    for (int c = 0; c < num_moment_components; ++c) {
      value[c] = 0.0;
    }
  };
  for_each_sum(clear);

  for_each_batch<Order, HasZ, HasY, HasX>(
      particle,
      [&](const Cell& cell, ParticleBatch& batch) {
        simd_f64 x[6];
        batch.load(x);
        const auto     w    = cell.get_weights(x);
        const simd_f64 used = xsimd::select(w.inside, batch.weight(), simd_f64(0.0));
        const simd_f64 vx   = x[3];
        const simd_f64 vy   = x[4];
        const simd_f64 vz   = x[5];
        const simd_f64 value[num_moment_components] = {
            simd_f64(1.0), vx, vy, vz, vx * vx, vy * vy, vz * vz, vx * vy, vy * vz, vx * vz};
        for (int jz = 0; jz < Cell::sz; ++jz) {
          for (int jy = 0; jy < Cell::sy; ++jy) {
            const simd_f64 wzy = used * w.z[jz] * w.y[jy];
            for (int jx = 0; jx < Cell::sx; ++jx) {
              const simd_f64 weight = wzy * w.x[jx];
              for (int c = 0; c < num_moment_components; ++c) {
                sum[jz][jy][jx][c] += weight * value[c];
              }
            }
          }
        }
        if (!xsimd::all(w.inside)) {
          const ParticleLanes inside(used);
          for (int k = 0; k < batch.size(); ++k) {
            if (inside.value[k] == 0) {
              deposit_particle<Order, HasZ, HasY, HasX>(particle, batch.particle(k), base, stride);
            }
          }
        }
      },
      [&](const Cell& cell) {
        float64* origin = cell.get_origin(base, stride);
        for_each_sum([&](int jz, int jy, int jx, const simd_f64* value) {
          float64* target = origin + jz * stride[0] + jy * stride[1] + jx * stride[2];
          for (int c = 0; c < num_moment_components; ++c) {
            target[c] += particle.m * xsimd::reduce_add(value[c]);
          }
        });
        for_each_sum(clear);
      });
}

/// moments of the kinetic species, sorted by cell before their last displacement, at the cell
/// centers with the second-order shape function
inline void deposit_moments(const ParticleVec& particles, nix::Array5D<float64>& moment, int order)
{
  moment.fill(0);

  for (int species = 0; species < static_cast<int>(particles.size()); ++species) {
    auto& particle = *particles[species];
    dispatch_shape(order, particle.has_zdim, particle.has_ydim, particle.has_xdim,
                   [&](auto n, auto z, auto y, auto x) {
                     deposit_species<n(), z(), y(), x()>(particle, moment, species);
                   });
  }
}

/// kinetic charge and current densities: the moments weighted by each species' q/m
inline void derive_current(const ParticleVec& particles, const nix::Array5D<float64>& moment,
                           nix::Array4D<float64>& current)
{
  current.fill(0);
  for (int iz = 0; iz < static_cast<int>(current.shape()[0]); ++iz) {
    for (int iy = 0; iy < static_cast<int>(current.shape()[1]); ++iy) {
      for (int ix = 0; ix < static_cast<int>(current.shape()[2]); ++ix) {
        for (int species = 0; species < static_cast<int>(particles.size()); ++species) {
          const auto& particle = *particles[species];
          if (particle.m == 0) {
            throw std::invalid_argument("Hybrid current conversion requires nonzero particle mass");
          }
          const float64 charge_to_mass = particle.q / particle.m;
          for (int component = 0; component < num_current_components; ++component) {
            current(iz, iy, ix, component) +=
                charge_to_mass * moment(iz, iy, ix, species, component);
          }
        }
      }
    }
  }
}
} // namespace hybrid::engine

#endif
