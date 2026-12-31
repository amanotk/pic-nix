// -*- C++ -*-
#ifndef _HYBRID_ENGINE_PARTICLE_HPP_
#define _HYBRID_ENGINE_PARTICLE_HPP_

#include "interpolation.hpp"

#include "nix/primitives.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace hybrid::engine
{
///
/// largest displacement of a particle with velocity during time_step, in units of the cell size
/// (all three directions, also those without extent, as in the legacy code)
///
inline float64 particle_courant_number(const nix::XtensorParticle& particle,
                                       const float64 velocity[3], float64 time_step)
{
  return std::max({std::abs(velocity[0] * time_step / particle.delx),
                   std::abs(velocity[1] * time_step / particle.dely),
                   std::abs(velocity[2] * time_step / particle.delz)});
}

/// copy the particles [first, Np) of xu to xv
inline void snapshot_particles(nix::XtensorParticle& particle, int first)
{
  if (first < particle.Np) {
    std::memcpy(&particle.xv(first, 0), &particle.xu(first, 0),
                static_cast<size_t>(particle.Np - first) * nix::Particle::Nc * sizeof(float64));
  }
}

inline void check_particle_courant_number(float64 courant)
{
  if (!(courant < 1.0)) {
    throw std::runtime_error("Hybrid particle push requires a cell CFL below one, got " +
                             std::to_string(courant));
  }
}

/// std::invalid_argument if the light speed or the mass of a species is zero
inline void check_push_arguments(const ParticleVec& particles, float64 light_speed)
{
  if (light_speed == 0) {
    throw std::invalid_argument("Hybrid particle push requires nonzero light speed");
  }
  for (const auto& particle : particles) {
    if (particle->m == 0) {
      throw std::invalid_argument("Hybrid particle push requires nonzero particle mass");
    }
  }
}

///
/// Push the particles of one species by time_step in the cell-centered field, with the stencil
/// fixed at compile time by the dimensions with extent, and keep the state before the push in xv.
/// Returns the largest Courant number after the push; throws std::runtime_error if a Courant
/// number is not below one, after copying the particles not pushed yet to xv as well.
///
template <bool HasZ, bool HasY, bool HasX>
float64 push_species(nix::XtensorParticle& particle, const nix::Array4D<float64>& field,
                     float64 time_step, float64 light_speed)
{
  const float64 charge_impulse   = 0.5 * time_step * particle.q / particle.m;
  const float64 magnetic_impulse = charge_impulse / light_speed;

  float64 max_courant = 0;
  int     ip          = 0;
  try {
    for (; ip < particle.Np; ++ip) {
      float64* xu = &particle.xu(ip, 0);
      float64* xv = &particle.xv(ip, 0);
      for (int component = 0; component < nix::Particle::Nc; ++component) {
        xv[component] = xu[component];
      }
      float64 position[3] = {xu[0], xu[1], xu[2]};
      float64 velocity[3] = {xu[3], xu[4], xu[5]};
      check_particle_courant_number(particle_courant_number(particle, velocity, time_step));

      // field at the half-step position
      for (int component = 0; component < 3; ++component) {
        position[component] += 0.5 * time_step * velocity[component];
      }
      float64 eb[num_field_components];
      interpolate_field(field, StaticShape<HasZ, HasY, HasX>(particle, position), eb);

      nix::primitives::push_boris_nonrelativistic(
          velocity[0], velocity[1], velocity[2], eb[0] * charge_impulse, eb[1] * charge_impulse,
          eb[2] * charge_impulse, eb[3] * magnetic_impulse, eb[4] * magnetic_impulse,
          eb[5] * magnetic_impulse);
      for (int component = 0; component < 3; ++component) {
        position[component] += 0.5 * time_step * velocity[component];
        xu[component]     = position[component];
        xu[component + 3] = velocity[component];
      }
      const float64 courant = particle_courant_number(particle, velocity, time_step);
      check_particle_courant_number(courant);
      max_courant = std::max(max_courant, courant);
    }
  } catch (...) {
    snapshot_particles(particle, ip + 1);
    throw;
  }
  return max_courant;
}

///
/// Push the particles by time_step in the cell-centered field, keeping the previous state in xv
/// for rollback_particles(). Every particle must move less than one cell before and after the
/// push, so that the interpolation and deposition stencils stay within the ghost cells; otherwise
/// all particles are restored and std::runtime_error is thrown. Returns the largest Courant number
/// after the push.
///
inline float64 push_particles(ParticleVec& particles, const nix::Array4D<float64>& field,
                              float64 time_step, float64 light_speed)
{
  check_push_arguments(particles, light_speed);

  float64 max_courant = 0;
  size_t  species     = 0;
  try {
    for (; species < particles.size(); ++species) {
      auto&         particle = *particles[species];
      const float64 courant  = dispatch_dimensions(
          particle.has_zdim, particle.has_ydim, particle.has_xdim, [&](auto z, auto y, auto x) {
            return push_species<decltype(z)::value, decltype(y)::value, decltype(x)::value>(
                particle, field, time_step, light_speed);
          });
      max_courant = std::max(max_courant, courant);
    }
  } catch (...) {
    // xv holds the state before the push of every particle: restore it
    for (size_t other = species + 1; other < particles.size(); ++other) {
      snapshot_particles(*particles[other], 0);
    }
    for (auto& particle : particles) {
      particle->swap();
    }
    throw;
  }
  return max_courant;
}

inline void rollback_particles(ParticleVec& particles)
{
  for (auto& particle : particles) {
    particle->swap();
  }
}
} // namespace hybrid::engine

#endif
