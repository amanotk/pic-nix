// -*- C++ -*-
#ifndef _HYBRID_ENGINE_SORTED_CELL_HPP_
#define _HYBRID_ENGINE_SORTED_CELL_HPP_

#include "interpolation.hpp"

#include "nix/primitives.hpp"
#include "nix/xtensor/xtensor_particle.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

///
/// Building blocks of the SIMD particle kernels for particles sorted by cell, as
/// XtensorParticle::sort() leaves them.
///
/// A SIMD lane holds one particle. All the particles of a batch have been sorted into the same
/// cell, so that they share the stencil around it: a kernel loads each value of the grid once for
/// all the lanes, and adds up a cell in registers before it writes to the grid. A particle that has
/// left its cell since the sort (a few percent of them in a step) needs another stencil: SortedAxis
/// tells its lane, and the kernel treats it one by one. The result is therefore correct for any
/// positions.
///
namespace hybrid::engine
{
/// particles in a batch
constexpr int particle_batch_size = nix::simd_f64::size;

/// aligned storage for the lanes of a SIMD register
struct alignas(nix::simd_f64::arch_type::alignment()) ParticleLanes {
  float64 value[particle_batch_size];

  ParticleLanes() = default;

  explicit ParticleLanes(nix::simd_f64 x)
  {
    x.store_aligned(value);
  }

  nix::simd_f64 load() const
  {
    return nix::simd_f64::load_aligned(value);
  }
};

///
/// Up to particle_batch_size particles in a row. The lanes beyond their number are filled with
/// copies of the first particle, so that a kernel can treat all the lanes alike.
///
class ParticleBatch
{
public:
  static constexpr int width = particle_batch_size;
  static constexpr int Nc    = nix::Particle::Nc;

  ParticleBatch(float64* xu, int count) : xu(xu), data(xu), count(count)
  {
    if (count < width) {
      for (int k = 0; k < width; ++k) {
        std::memcpy(&buffer[Nc * k], xu + (k < count ? Nc * k : 0), Nc * sizeof(float64));
      }
      data = buffer;
    }
  }

  ParticleBatch(const ParticleBatch&)            = delete;
  ParticleBatch& operator=(const ParticleBatch&) = delete;

  int size() const
  {
    return count;
  }

  /// the particle in lane k
  const float64* particle(int k) const
  {
    return data + Nc * k;
  }

  /// 1 in the lanes of the particles and 0 in those of the copies
  nix::simd_f64 weight() const
  {
    ParticleLanes lanes;
    for (int k = 0; k < width; ++k) {
      lanes.value[k] = k < count ? 1.0 : 0.0;
    }
    return lanes.load();
  }

  /// position and velocity
  void load(nix::simd_f64 x[6]) const
  {
    nix::primitives::load_particle<6, Nc>(data, x);
  }

  void store(const nix::simd_f64 x[6])
  {
    nix::primitives::store_particle<6, Nc>(data, x);
    if (count < width) {
      std::memcpy(xu, buffer, count * Nc * sizeof(float64));
    }
  }

private:
  float64* xu;
  float64* data;
  int      count;
  float64  buffer[width * Nc];
};

///
/// The cell of a batch along one dimension: the weights of the shape function on its stencil (a
/// single cell without extent), and the lanes for which they hold
///
template <int Order, bool HasDim>
class SortedAxis
{
public:
  using Stencil   = ShapeStencil<Order>;
  using simd_f64  = nix::simd_f64;
  using simd_bool = typename simd_f64::batch_bool_type;

  static constexpr int size  = HasDim ? Stencil::size : 1;
  static constexpr int first = HasDim ? Stencil::first : 0;

  /// the cell-th cell of the grid starting at xmin with spacing delta
  SortedAxis(float64 xmin, float64 delta, int cell)
      : center(xmin + (cell + Stencil::center) * delta), rdx(1 / delta)
  {
  }

  /// weights at x; returns the lanes in the cell
  simd_bool set_weights(simd_f64 x, simd_f64 w[]) const
  {
    if constexpr (HasDim) {
      nix::primitives::shape_mc<Order>(x, center, rdx, w);
      const simd_f64 delta = (x - center) * rdx;
      if constexpr (Stencil::is_odd) {
        return delta >= simd_f64(0.0) && delta <= simd_f64(1.0);
      } else {
        return xsimd::abs(delta) <= simd_f64(0.5);
      }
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
/// The cell of a batch: its weights in each dimension, and the first point of its stencil in an
/// array on the grid of the chunk
///
template <int Order, bool HasZ, bool HasY, bool HasX>
class SortedCell
{
public:
  using simd_f64  = nix::simd_f64;
  using simd_bool = typename simd_f64::batch_bool_type;

  static constexpr int sz = SortedAxis<Order, HasZ>::size;
  static constexpr int sy = SortedAxis<Order, HasY>::size;
  static constexpr int sx = SortedAxis<Order, HasX>::size;

  struct Weights {
    simd_f64  z[Order + 1], y[Order + 1], x[Order + 1];
    simd_bool inside; ///< lanes for which they hold
  };

  SortedCell(const nix::XtensorParticle& particle, int iz, int iy, int ix)
      : axis_z(particle.zmin, particle.delz, iz), axis_y(particle.ymin, particle.dely, iy),
        axis_x(particle.xmin, particle.delx, ix),
        first{particle.Lbz + iz + SortedAxis<Order, HasZ>::first,
              particle.Lby + iy + SortedAxis<Order, HasY>::first,
              particle.Lbx + ix + SortedAxis<Order, HasX>::first}
  {
  }

  Weights get_weights(const simd_f64 position[3]) const
  {
    Weights w;
    w.inside = axis_z.set_weights(position[2], w.z) && axis_y.set_weights(position[1], w.y) &&
               axis_x.set_weights(position[0], w.x);
    return w;
  }

  /// first point of the stencil in an array [z, y, x, ...] with the given strides
  template <typename T, typename Stride>
  T* get_origin(T* data, const Stride& stride) const
  {
    return data + first[0] * stride[0] + first[1] * stride[1] + first[2] * stride[2];
  }

private:
  SortedAxis<Order, HasZ> axis_z;
  SortedAxis<Order, HasY> axis_y;
  SortedAxis<Order, HasX> axis_x;
  int                     first[3];
};

///
/// Call function(cell, batch) for the particles of a species in batches, with the SortedCell of
/// each batch, and finish(cell) after the last batch of a cell. std::logic_error if the particles
/// have not been sorted.
///
/// The cell beyond the upper end of a dimension holds the particles in the upper half of the last
/// cell for an odd order, and otherwise those at the boundary within round-off.
///
template <int Order, bool HasZ, bool HasY, bool HasX, typename Function, typename Finish>
void for_each_batch(nix::XtensorParticle& particle, Function&& function, Finish&& finish)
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
        const int begin = particle.pindex(index);
        const int end   = particle.pindex(index + 1);
        if (begin == end) {
          continue;
        }
        const SortedCell<Order, HasZ, HasY, HasX> cell(particle, iz, iy, ix);
        for (int ip = begin; ip < end; ip += particle_batch_size) {
          ParticleBatch batch(&particle.xu(ip, 0), std::min(particle_batch_size, end - ip));
          function(cell, batch);
        }
        finish(cell);
      }
    }
  }
}
} // namespace hybrid::engine

#endif
