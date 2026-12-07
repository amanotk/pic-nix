// -*- C++ -*-
#ifndef _HYBRID_ENGINE_PARTICLE_HPP_
#define _HYBRID_ENGINE_PARTICLE_HPP_

#include "interpolation.hpp"

#include "hybrid_chunk.hpp"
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

///
/// Push the particles by time_step in the cell-centered field, keeping the previous state in xv
/// for rollback_particles(). Every particle must move less than one cell before and after the
/// push, so that the interpolation and deposition stencils stay within the ghost cells; otherwise
/// all particles are restored and std::runtime_error is thrown. Returns the largest Courant number
/// after the push.
///
inline float64 push_particles(HybridChunk::DataContainer& data, const nix::Array4D<float64>& field,
                              float64 time_step)
{
  if (data.light_speed == 0) {
    throw std::invalid_argument("Hybrid particle push requires nonzero light speed");
  }

  for (const auto& particle : data.particles) {
    if (particle->m == 0) {
      throw std::invalid_argument("Hybrid particle push requires nonzero particle mass");
    }
  }

  for (auto& particle : data.particles) {
    if (particle->Np > 0) {
      std::memcpy(particle->xv.data(), particle->xu.data(),
                  static_cast<size_t>(particle->Np) * nix::Particle::Nc * sizeof(float64));
    }
  }

  const auto check_courant_number = [](float64 courant) {
    if (!(courant < 1.0)) {
      throw std::runtime_error("Hybrid particle push requires a cell CFL below one, got " +
                               std::to_string(courant));
    }
  };

  float64 max_courant = 0;
  try {
    for (auto& particle : data.particles) {
      const float64 charge_impulse   = 0.5 * time_step * particle->q / particle->m;
      const float64 magnetic_impulse = charge_impulse / data.light_speed;
      for (int ip = 0; ip < particle->Np; ++ip) {
        float64 position[3] = {particle->xu(ip, 0), particle->xu(ip, 1), particle->xu(ip, 2)};
        float64 velocity[3] = {particle->xu(ip, 3), particle->xu(ip, 4), particle->xu(ip, 5)};
        check_courant_number(particle_courant_number(*particle, velocity, time_step));

        // field at the half-step position
        for (int component = 0; component < 3; ++component) {
          position[component] += 0.5 * time_step * velocity[component];
        }
        float64 eb[num_field_components];
        interpolate_field(field, particle_shape(*particle, position), eb);

        nix::primitives::push_boris_nonrelativistic(
            velocity[0], velocity[1], velocity[2], eb[0] * charge_impulse, eb[1] * charge_impulse,
            eb[2] * charge_impulse, eb[3] * magnetic_impulse, eb[4] * magnetic_impulse,
            eb[5] * magnetic_impulse);
        for (int component = 0; component < 3; ++component) {
          position[component] += 0.5 * time_step * velocity[component];
          particle->xu(ip, component)     = position[component];
          particle->xu(ip, component + 3) = velocity[component];
        }
        const float64 courant = particle_courant_number(*particle, velocity, time_step);
        check_courant_number(courant);
        max_courant = std::max(max_courant, courant);
      }
    }
  } catch (...) {
    for (auto& particle : data.particles) {
      particle->swap();
    }
    throw;
  }
  return max_courant;
}

inline void rollback_particles(HybridChunk::DataContainer& data)
{
  for (auto& particle : data.particles) {
    particle->swap();
  }
}
} // namespace hybrid::engine

#endif
