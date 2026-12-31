// -*- C++ -*-
#ifndef _HYBRID_ENGINE_MOMENT_HPP_
#define _HYBRID_ENGINE_MOMENT_HPP_

#include "interpolation.hpp"

#include <stdexcept>

namespace hybrid::engine
{
/// add the moments of the particle xu to the array of a species starting at base
template <bool HasZ, bool HasY, bool HasX, typename Stride>
inline void deposit_particle(const nix::XtensorParticle& particle, const float64* xu, float64* base,
                             const Stride& stride)
{
  using Shape               = StaticShape<HasZ, HasY, HasX>;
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
/// Moments of one kinetic species at the cell centers with the second-order shape function, with
/// the stencil fixed at compile time by the dimensions with extent. The contribution of each
/// particle is added to moment_kinetic[z, y, x, species, ...].
///
template <bool HasZ, bool HasY, bool HasX>
void deposit_species(const nix::XtensorParticle& particle, nix::Array5D<float64>& moment,
                     int species)
{
  const auto& stride = moment.strides();
  float64*    base   = moment.data() + species * stride[3];
  for (int ip = 0; ip < particle.Np; ++ip) {
    deposit_particle<HasZ, HasY, HasX>(particle, &particle.xu(ip, 0), base, stride);
  }
}

/// moments of the kinetic species at the cell centers with the second-order shape function
inline void deposit_moments(const ParticleVec& particles, nix::Array5D<float64>& moment)
{
  moment.fill(0);

  for (int species = 0; species < static_cast<int>(particles.size()); ++species) {
    const auto& particle = *particles[species];
    dispatch_dimensions(
        particle.has_zdim, particle.has_ydim, particle.has_xdim, [&](auto z, auto y, auto x) {
          deposit_species<decltype(z)::value, decltype(y)::value, decltype(x)::value>(
              particle, moment, species);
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
