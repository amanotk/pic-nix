// -*- C++ -*-
#ifndef _HYBRID_ENGINE_PARTICLE_SORTED_HPP_
#define _HYBRID_ENGINE_PARTICLE_SORTED_HPP_

#include "interpolation.hpp"
#include "moment.hpp"
#include "particle.hpp"

#include "nix/primitives.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

///
/// SIMD versions of the particle push and of the moment deposit for particles sorted by cell, as
/// XtensorParticle::sort() leaves them.
///
/// A SIMD lane holds one particle. All the lanes of a batch start from particles of the same cell,
/// so that they share the 3 x 3 x 3 stencil around it: the push loads each field value once for all
/// the lanes, and the deposit adds up a cell in registers before it writes to the grid. A particle
/// that has left its cell since the sort (a few percent of them in a step) needs another stencil:
/// its lane is replaced by the scalar kernel. The result is therefore correct for any order of the
/// particles, and equal to that of the scalar kernels up to round-off.
///
namespace hybrid::engine
{
/// particles in a SIMD register
constexpr int particle_batch_size = nix::simd_f64::size;

/// aligned storage for the lanes of a SIMD register
struct alignas(nix::simd_f64::arch_type::alignment()) ParticleLanes {
  float64 value[particle_batch_size];
};

///
/// The cell of a batch along one dimension: the weights of its three cells (one without extent),
/// and the lanes for which they hold
///
template <bool HasDim>
class SortedAxis
{
public:
  using simd_f64  = nix::simd_f64;
  using simd_bool = typename simd_f64::batch_bool_type;

  static constexpr int size = HasDim ? 3 : 1;

  /// cell number cell of the grid starting at xmin with spacing delta
  SortedAxis(float64 xmin, float64 delta, int cell)
      : center(xmin + (cell + 0.5) * delta), rdx(1 / delta)
  {
  }

  /// weights at x; returns the lanes in the cell
  simd_bool set_weights(simd_f64 x, simd_f64 w[3]) const
  {
    if constexpr (HasDim) {
      nix::primitives::shape_mc<2>(x, center, rdx, w);
      return xsimd::abs((x - center) * rdx) <= simd_f64(0.5);
    } else {
      w[0] = 1.0;
      return simd_bool(true);
    }
  }

private:
  simd_f64 center;
  simd_f64 rdx;
};

///
/// Call function(iz, iy, ix, first, last) for every cell with particles [first, last), with the
/// numbers of the cell from the lower corner of the chunk. The cell beyond the upper end of a
/// dimension holds particles at the boundary within round-off.
///
template <bool HasZ, bool HasY, bool HasX, typename Particle, typename Function>
void for_each_sorted_cell(Particle& particle, Function&& function)
{
  if (particle.pindex(particle.Ng) != particle.Np) {
    throw std::logic_error("Hybrid particles are not sorted");
  }
  const int nz = HasZ ? particle.Ubz - particle.Lbz + 2 : 1;
  const int ny = HasY ? particle.Uby - particle.Lby + 2 : 1;
  const int nx = HasX ? particle.Ubx - particle.Lbx + 2 : 1;
  for (int iz = 0; iz < nz; ++iz) {
    for (int iy = 0; iy < ny; ++iy) {
      for (int ix = 0; ix < nx; ++ix) {
        const int index = particle.flatindex(iz, iy, ix);
        if (index >= particle.Ng) {
          continue;
        }
        const int first = particle.pindex(index);
        const int last  = particle.pindex(index + 1);
        if (first < last) {
          function(iz, iy, ix, first, last);
        }
      }
    }
  }
}

///
/// Push the particles of one species by time_step in the cell-centered field. The same scheme as
/// push_species(), but the state before the push is not kept. Throws std::runtime_error if a
/// Courant number is not below one; the particles are not restored then.
///
template <bool HasZ, bool HasY, bool HasX>
void push_sorted_species(nix::XtensorParticle& particle, const nix::Array4D<float64>& field,
                         float64 time_step, float64 light_speed)
{
  using nix::simd_f64;
  constexpr int width = particle_batch_size;
  constexpr int Nc    = nix::Particle::Nc;

  const float64  charge_impulse   = 0.5 * time_step * particle.q / particle.m;
  const float64  magnetic_impulse = charge_impulse / light_speed;
  const simd_f64 half_step        = 0.5 * time_step;
  const simd_f64 courant[3]       = {std::abs(time_step / particle.delx),
                                     std::abs(time_step / particle.dely),
                                     std::abs(time_step / particle.delz)};
  const auto&    stride           = field.strides();

  // false also for a velocity that is not a number
  const auto is_slow = [&](const simd_f64 v[3]) {
    return xsimd::all(xsimd::abs(v[0]) * courant[0] < simd_f64(1.0) &&
                      xsimd::abs(v[1]) * courant[1] < simd_f64(1.0) &&
                      xsimd::abs(v[2]) * courant[2] < simd_f64(1.0));
  };
  const auto check = [&](const simd_f64 v[3]) {
    if (!is_slow(v)) {
      for (int c = 0; c < 3; ++c) {
        ParticleLanes lanes;
        (xsimd::abs(v[c]) * courant[c]).store_aligned(lanes.value);
        for (float64 value : lanes.value) {
          check_particle_courant_number(value);
        }
      }
    }
  };

  for_each_sorted_cell<HasZ, HasY, HasX>(particle, [&](int iz, int iy, int ix, int first,
                                                       int last) {
    const SortedAxis<HasZ> axis_z(particle.zmin, particle.delz, iz);
    const SortedAxis<HasY> axis_y(particle.ymin, particle.dely, iy);
    const SortedAxis<HasX> axis_x(particle.xmin, particle.delx, ix);
    const float64*         origin = field.data() + (particle.Lbz + iz - HasZ) * stride[0] +
                            (particle.Lby + iy - HasY) * stride[1] +
                            (particle.Lbx + ix - HasX) * stride[2];

    for (int ip = first; ip < last; ip += width) {
      // the last batch of the cell is filled up with copies of its first particle
      const int count = std::min(width, last - ip);
      float64   buffer[width * Nc];
      float64*  xu = &particle.xu(ip, 0);
      if (count < width) {
        for (int k = 0; k < width; ++k) {
          std::memcpy(&buffer[Nc * k], xu + (k < count ? Nc * k : 0), Nc * sizeof(float64));
        }
        xu = buffer;
      }
      simd_f64 x[6];
      nix::primitives::load_particle<6, Nc>(xu, x);
      simd_f64* v = x + 3;
      check(v);

      // field at the half-step position
      for (int c = 0; c < 3; ++c) {
        x[c] += half_step * v[c];
      }
      simd_f64   wz[3], wy[3], wx[3];
      const auto inside = axis_z.set_weights(x[2], wz) && axis_y.set_weights(x[1], wy) &&
                          axis_x.set_weights(x[0], wx);
      simd_f64 eb[num_field_components];
      for (auto& value : eb) {
        value = 0.0;
      }
      for (int jz = 0; jz < axis_z.size; ++jz) {
        for (int jy = 0; jy < axis_y.size; ++jy) {
          const simd_f64 wzy = wz[jz] * wy[jy];
          const float64* row = origin + jz * stride[0] + jy * stride[1];
          for (int jx = 0; jx < axis_x.size; ++jx) {
            const simd_f64 weight = wzy * wx[jx];
            const float64* value  = row + jx * stride[2];
            for (int c = 0; c < num_field_components; ++c) {
              eb[c] += weight * simd_f64(value[c]);
            }
          }
        }
      }
      if (!xsimd::all(inside)) {
        ParticleLanes in, position[3], lanes[num_field_components];
        xsimd::select(inside, simd_f64(1.0), simd_f64(0.0)).store_aligned(in.value);
        for (int c = 0; c < 3; ++c) {
          x[c].store_aligned(position[c].value);
        }
        for (int c = 0; c < num_field_components; ++c) {
          eb[c].store_aligned(lanes[c].value);
        }
        // the copies as well, since the velocity of every lane is checked below
        for (int k = 0; k < width; ++k) {
          if (in.value[k] == 0) {
            const float64 point[3] = {position[0].value[k], position[1].value[k],
                                      position[2].value[k]};
            float64       value[num_field_components];
            interpolate_field(field, StaticShape<HasZ, HasY, HasX>(particle, point), value);
            for (int c = 0; c < num_field_components; ++c) {
              lanes[c].value[k] = value[c];
            }
          }
        }
        for (int c = 0; c < num_field_components; ++c) {
          eb[c] = simd_f64::load_aligned(lanes[c].value);
        }
      }

      const simd_f64 qe = charge_impulse;
      const simd_f64 qb = magnetic_impulse;
      nix::primitives::push_boris_nonrelativistic(v[0], v[1], v[2], eb[0] * qe, eb[1] * qe,
                                                  eb[2] * qe, eb[3] * qb, eb[4] * qb, eb[5] * qb);
      check(v);
      for (int c = 0; c < 3; ++c) {
        x[c] += half_step * v[c];
      }
      nix::primitives::store_particle<6, Nc>(xu, x);
      if (count < width) {
        std::memcpy(&particle.xu(ip, 0), buffer, count * Nc * sizeof(float64));
      }
    }
  });
}

/// push_sorted_species() for every species; the arguments are those of push_particles()
inline void push_sorted_particles(ParticleVec& particles, const nix::Array4D<float64>& field,
                                  float64 time_step, float64 light_speed)
{
  check_push_arguments(particles, light_speed);
  for (auto& particle : particles) {
    dispatch_dimensions(
        particle->has_zdim, particle->has_ydim, particle->has_xdim, [&](auto z, auto y, auto x) {
          push_sorted_species<decltype(z)::value, decltype(y)::value, decltype(x)::value>(
              *particle, field, time_step, light_speed);
        });
  }
}

/// the moments of deposit_species(), for particles sorted by cell before their last displacement
template <bool HasZ, bool HasY, bool HasX>
void deposit_sorted_species(nix::XtensorParticle& particle, nix::Array5D<float64>& moment,
                            int species)
{
  using nix::simd_f64;
  constexpr int width = particle_batch_size;
  constexpr int Nc    = nix::Particle::Nc;
  constexpr int size  = SortedAxis<HasZ>::size * SortedAxis<HasY>::size * SortedAxis<HasX>::size;

  const auto& stride = moment.strides();
  float64*    base   = moment.data() + species * stride[3];

  for_each_sorted_cell<HasZ, HasY, HasX>(
      particle, [&](int iz, int iy, int ix, int first, int last) {
        const SortedAxis<HasZ> axis_z(particle.zmin, particle.delz, iz);
        const SortedAxis<HasY> axis_y(particle.ymin, particle.dely, iy);
        const SortedAxis<HasX> axis_x(particle.xmin, particle.delx, ix);

        // moments per mass of the particles in the cell, for each lane
        simd_f64 sum[size][num_moment_components];
        for (auto& cell : sum) {
          for (auto& value : cell) {
            value = 0.0;
          }
        }

        for (int ip = first; ip < last; ip += width) {
          // the last batch of the cell is filled up with copies of its first particle without
          // weight
          const int      count = std::min(width, last - ip);
          float64        buffer[width * Nc];
          const float64* xu = &particle.xu(ip, 0);
          ParticleLanes  in;
          for (int k = 0; k < width; ++k) {
            in.value[k] = k < count ? 1.0 : 0.0;
          }
          const simd_f64 filled = simd_f64::load_aligned(in.value);
          if (count < width) {
            for (int k = 0; k < width; ++k) {
              std::memcpy(&buffer[Nc * k], xu + (k < count ? Nc * k : 0), Nc * sizeof(float64));
            }
            xu = buffer;
          }
          simd_f64 x[6];
          nix::primitives::load_particle<6, Nc>(xu, x);

          simd_f64   wz[3], wy[3], wx[3];
          const auto inside = axis_z.set_weights(x[2], wz) && axis_y.set_weights(x[1], wy) &&
                              axis_x.set_weights(x[0], wx);
          const simd_f64 used = xsimd::select(inside, filled, simd_f64(0.0));

          const simd_f64 vx = x[3], vy = x[4], vz = x[5];
          const simd_f64 value[num_moment_components] = {
              simd_f64(1.0), vx, vy, vz, vx * vx, vy * vy, vz * vz, vx * vy, vy * vz, vx * vz};
          simd_f64(*cell)[num_moment_components] = sum;
          for (int jz = 0; jz < axis_z.size; ++jz) {
            for (int jy = 0; jy < axis_y.size; ++jy) {
              const simd_f64 wzy = used * wz[jz] * wy[jy];
              for (int jx = 0; jx < axis_x.size; ++jx, ++cell) {
                const simd_f64 weight = wzy * wx[jx];
                for (int c = 0; c < num_moment_components; ++c) {
                  (*cell)[c] += weight * value[c];
                }
              }
            }
          }
          if (!xsimd::all(inside)) {
            used.store_aligned(in.value);
            for (int k = 0; k < count; ++k) {
              if (in.value[k] == 0) {
                deposit_particle<HasZ, HasY, HasX>(particle, xu + Nc * k, base, stride);
              }
            }
          }
        }

        float64* origin = base + (particle.Lbz + iz - HasZ) * stride[0] +
                          (particle.Lby + iy - HasY) * stride[1] +
                          (particle.Lbx + ix - HasX) * stride[2];
        const simd_f64(*cell)[num_moment_components] = sum;
        for (int jz = 0; jz < axis_z.size; ++jz) {
          for (int jy = 0; jy < axis_y.size; ++jy) {
            for (int jx = 0; jx < axis_x.size; ++jx, ++cell) {
              float64* target = origin + jz * stride[0] + jy * stride[1] + jx * stride[2];
              for (int c = 0; c < num_moment_components; ++c) {
                target[c] += particle.m * xsimd::reduce_add((*cell)[c]);
              }
            }
          }
        }
      });
}

/// deposit_sorted_species() for every species; the arguments are those of deposit_moments()
inline void deposit_sorted_moments(const ParticleVec& particles, nix::Array5D<float64>& moment)
{
  moment.fill(0);
  for (int species = 0; species < static_cast<int>(particles.size()); ++species) {
    auto& particle = *particles[species];
    dispatch_dimensions(
        particle.has_zdim, particle.has_ydim, particle.has_xdim, [&](auto z, auto y, auto x) {
          deposit_sorted_species<decltype(z)::value, decltype(y)::value, decltype(x)::value>(
              particle, moment, species);
        });
  }
}
} // namespace hybrid::engine

#endif
