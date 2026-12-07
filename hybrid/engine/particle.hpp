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

namespace hybrid::engine
{
inline float64 particle_cfl(const HybridChunk::DataContainer& data, float64 time_step)
{
  float64 result = 0;
  for (const auto& particle : data.particles) {
    for (int ip = 0; ip < particle->Np; ++ip) {
      result = std::max({result, std::abs(particle->xu(ip, 3) * time_step / particle->delx),
                         std::abs(particle->xu(ip, 4) * time_step / particle->dely),
                         std::abs(particle->xu(ip, 5) * time_step / particle->delz)});
    }
  }
  return result;
}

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
    for (int ip = 0; ip < particle->Np; ++ip) {
      const float64 initial_cfl =
          std::max({std::abs(particle->xu(ip, 3) * time_step / particle->delx),
                    std::abs(particle->xu(ip, 4) * time_step / particle->dely),
                    std::abs(particle->xu(ip, 5) * time_step / particle->delz)});
      if (initial_cfl >= 1.0) {
        throw std::runtime_error("Hybrid particle push requires cell CFL below one");
      }
    }
  }

  for (auto& particle : data.particles) {
    if (particle->Np > 0) {
      std::memcpy(particle->xv.data(), particle->xu.data(),
                  static_cast<size_t>(particle->Np) * nix::Particle::Nc * sizeof(float64));
    }
  }

  float64 max_cfl = 0;
  try {
    for (auto& particle : data.particles) {
      const float64 charge_impulse   = 0.5 * time_step * particle->q / particle->m;
      const float64 magnetic_impulse = charge_impulse / data.light_speed;
      for (int ip = 0; ip < particle->Np; ++ip) {
        float64 position[3] = {particle->xu(ip, 0), particle->xu(ip, 1), particle->xu(ip, 2)};
        float64 velocity[3] = {particle->xu(ip, 3), particle->xu(ip, 4), particle->xu(ip, 5)};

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
        const float64 current_cfl = std::max({std::abs(velocity[0] * time_step / particle->delx),
                                              std::abs(velocity[1] * time_step / particle->dely),
                                              std::abs(velocity[2] * time_step / particle->delz)});
        if (current_cfl >= 1.0) {
          throw std::runtime_error("Hybrid particle push requires cell CFL below one");
        }
        max_cfl = std::max(max_cfl, current_cfl);
      }
    }
  } catch (...) {
    for (auto& particle : data.particles) {
      particle->swap();
    }
    throw;
  }
  return max_cfl;
}

inline void rollback_particles(HybridChunk::DataContainer& data)
{
  for (auto& particle : data.particles) {
    particle->swap();
  }
}
} // namespace hybrid::engine

#endif
