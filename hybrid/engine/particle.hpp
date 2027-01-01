// -*- C++ -*-
#ifndef _HYBRID_ENGINE_PARTICLE_HPP_
#define _HYBRID_ENGINE_PARTICLE_HPP_

#include "interpolation.hpp"
#include "sorted_cell.hpp"

#include "nix/primitives.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace hybrid::engine
{
/// courant is the displacement of a particle in a step in units of the cell size, in each of the
/// three directions (also those without extent, as in the legacy code)
inline void check_particle_courant_number(float64 courant)
{
  if (!(courant < 1.0)) {
    throw std::runtime_error("Hybrid particle push requires a cell CFL below one, got " +
                             std::to_string(courant));
  }
}

///
/// cell-centered field at the positions of a batch, from the stencil of its cell; a particle
/// outside of it is interpolated one by one
///
template <int Order, bool HasZ, bool HasY, bool HasX>
void interpolate_batch(const nix::XtensorParticle& particle, const nix::Array4D<float64>& field,
                       const SortedCell<Order, HasZ, HasY, HasX>& cell,
                       const nix::simd_f64 position[3], nix::simd_f64 result[num_field_components])
{
  using nix::simd_f64;
  const auto&    stride = field.strides();
  const float64* origin = cell.get_origin(field.data(), stride);
  const auto     w      = cell.get_weights(position);

  for (int c = 0; c < num_field_components; ++c) {
    result[c] = 0.0;
  }
  for (int jz = 0; jz < cell.sz; ++jz) {
    for (int jy = 0; jy < cell.sy; ++jy) {
      const simd_f64 wzy = w.z[jz] * w.y[jy];
      for (int jx = 0; jx < cell.sx; ++jx) {
        const simd_f64 weight = wzy * w.x[jx];
        const float64* value  = origin + jz * stride[0] + jy * stride[1] + jx * stride[2];
        for (int c = 0; c < num_field_components; ++c) {
          result[c] += weight * simd_f64(value[c]);
        }
      }
    }
  }
  if (xsimd::all(w.inside)) {
    return;
  }

  // all the lanes, also those of copies, since the push checks the velocity of each
  const ParticleLanes inside(xsimd::select(w.inside, simd_f64(1.0), simd_f64(0.0)));
  const ParticleLanes x(position[0]), y(position[1]), z(position[2]);
  ParticleLanes       lanes[num_field_components];
  for (int c = 0; c < num_field_components; ++c) {
    lanes[c] = ParticleLanes(result[c]);
  }
  for (int k = 0; k < particle_batch_size; ++k) {
    if (inside.value[k] == 0) {
      const float64 point[3] = {x.value[k], y.value[k], z.value[k]};
      float64       value[num_field_components];
      interpolate_field(field, ParticleShape<Order, HasZ, HasY, HasX>(particle, point), value);
      for (int c = 0; c < num_field_components; ++c) {
        lanes[c].value[k] = value[c];
      }
    }
  }
  for (int c = 0; c < num_field_components; ++c) {
    result[c] = lanes[c].load();
  }
}

///
/// Push the particles of one species, sorted by cell, by time_step in the cell-centered field, with
/// the stencil fixed at compile time by the order and the dimensions with extent
///
template <int Order, bool HasZ, bool HasY, bool HasX>
void push_species(nix::XtensorParticle& particle, const nix::Array4D<float64>& field,
                  float64 time_step, float64 light_speed)
{
  using nix::simd_f64;
  const float64  impulse          = 0.5 * time_step * particle.q / particle.m;
  const simd_f64 electric_impulse = impulse;
  const simd_f64 magnetic_impulse = impulse / light_speed;
  const simd_f64 half_step        = 0.5 * time_step;
  const simd_f64 courant[3]       = {std::abs(time_step / particle.delx),
                                     std::abs(time_step / particle.dely),
                                     std::abs(time_step / particle.delz)};

  const auto check_velocity = [&](const simd_f64 v[3]) {
    // false also for a velocity that is not a number
    if (!xsimd::all(xsimd::abs(v[0]) * courant[0] < simd_f64(1.0) &&
                    xsimd::abs(v[1]) * courant[1] < simd_f64(1.0) &&
                    xsimd::abs(v[2]) * courant[2] < simd_f64(1.0))) {
      for (int c = 0; c < 3; ++c) {
        for (float64 lane : ParticleLanes(xsimd::abs(v[c]) * courant[c]).value) {
          check_particle_courant_number(lane);
        }
      }
    }
  };

  for_each_batch<Order, HasZ, HasY, HasX>(
      particle,
      [&](const auto& cell, ParticleBatch& batch) {
        simd_f64 x[6];
        batch.load(x);
        simd_f64* v = x + 3;
        check_velocity(v);

        // field at the half-step position
        for (int c = 0; c < 3; ++c) {
          x[c] += half_step * v[c];
        }
        simd_f64 eb[num_field_components];
        interpolate_batch(particle, field, cell, x, eb);

        nix::primitives::push_boris_nonrelativistic(
            v[0], v[1], v[2], eb[0] * electric_impulse, eb[1] * electric_impulse,
            eb[2] * electric_impulse, eb[3] * magnetic_impulse, eb[4] * magnetic_impulse,
            eb[5] * magnetic_impulse);
        check_velocity(v);
        for (int c = 0; c < 3; ++c) {
          x[c] += half_step * v[c];
        }
        batch.store(x);
      },
      [](const auto&) {});
}

///
/// Push the particles, sorted by cell, by time_step in the cell-centered field with the shape
/// function of the given order. Every particle must move less than one cell before and after the
/// push, so that the interpolation and deposition stencils stay within the ghost cells; otherwise
/// std::runtime_error is thrown, and the particles are left in the middle of the push.
///
inline void push_particles(ParticleVec& particles, const nix::Array4D<float64>& field,
                           float64 time_step, float64 light_speed, int order)
{
  if (light_speed == 0) {
    throw std::invalid_argument("Hybrid particle push requires nonzero light speed");
  }
  for (const auto& particle : particles) {
    if (particle->m == 0) {
      throw std::invalid_argument("Hybrid particle push requires nonzero particle mass");
    }
  }
  for (auto& particle : particles) {
    dispatch_shape(order, particle->has_zdim, particle->has_ydim, particle->has_xdim,
                   [&](auto n, auto z, auto y, auto x) {
                     push_species<n(), z(), y(), x()>(*particle, field, time_step, light_speed);
                   });
  }
}

/// keep the state of the particles for rollback_particles()
inline void save_particles(ParticleVec& particles)
{
  for (auto& particle : particles) {
    std::memcpy(particle->xv.data(), particle->xu.data(),
                static_cast<size_t>(particle->Np) * nix::Particle::Nc * sizeof(float64));
  }
}

/// back to the state of save_particles()
inline void rollback_particles(ParticleVec& particles)
{
  for (auto& particle : particles) {
    particle->swap();
  }
}
} // namespace hybrid::engine

#endif
