// -*- C++ -*-
#ifndef _HYBRID_ENGINE_INTERPOLATION_HPP_
#define _HYBRID_ENGINE_INTERPOLATION_HPP_

#include "hybrid.hpp"
#include "nix/array_types.hpp"
#include "nix/primitives.hpp"
#include "nix/xtensor/xtensor_particle.hpp"

#include <type_traits>

namespace hybrid::engine
{
///
/// Second-order (MC2) shape function of a particle on the cell-centered grid. Along each
/// dimension the stencil is the nearest cell and its two neighbors, starting at index i0 with the
/// weights w; a dimension without extent has the single cell Lb with weight one.
///
struct ParticleShape {
  int     iz0, iy0, ix0; ///< first cell of the stencil
  int     sz, sy, sx;    ///< stencil size (3, or 1 without extent)
  float64 wz[3], wy[3], wx[3];
};

///
/// First cell of the stencil along one dimension of the grid starting at xmin with spacing delta,
/// and its weights w (three, or the single cell lb with weight one without extent).
///
template <bool HasDim>
inline int axis_shape(float64 x, float64 xmin, float64 delta, int lb, float64 w[])
{
  if constexpr (HasDim) {
    const float64 rdx = 1 / delta;
    const int     i   = nix::primitives::digitize(x, xmin, rdx);
    nix::primitives::shape_mc<2>(x, xmin + (i + 0.5) * delta, rdx, w);
    return lb + i - 1;
  } else {
    w[0] = 1;
    return lb;
  }
}

/// stencil and weights along one dimension of the grid starting at xmin with spacing delta
inline void shape_weights(bool has_dim, float64 x, float64 xmin, float64 delta, int lb, int& i0,
                          int& size, float64 w[3])
{
  if (!has_dim) {
    i0   = axis_shape<false>(x, xmin, delta, lb, w);
    size = 1;
    w[1] = 0;
    w[2] = 0;
    return;
  }
  i0   = axis_shape<true>(x, xmin, delta, lb, w);
  size = 3;
}

/// shape function of a particle at position (x, y, z) in the chunk of particle
inline ParticleShape particle_shape(const nix::XtensorParticle& particle, const float64 position[3])
{
  ParticleShape shape;
  shape_weights(particle.has_xdim, position[0], particle.xmin, particle.delx, particle.Lbx,
                shape.ix0, shape.sx, shape.wx);
  shape_weights(particle.has_ydim, position[1], particle.ymin, particle.dely, particle.Lby,
                shape.iy0, shape.sy, shape.wy);
  shape_weights(particle.has_zdim, position[2], particle.zmin, particle.delz, particle.Lbz,
                shape.iz0, shape.sz, shape.wz);
  return shape;
}

/// cell-centered field interpolated with the particle shape
inline void interpolate_field(const nix::Array4D<float64>& field, const ParticleShape& shape,
                              float64 result[num_field_components])
{
  for (int component = 0; component < num_field_components; ++component) {
    result[component] = 0;
  }
  for (int jz = 0; jz < shape.sz; ++jz) {
    for (int jy = 0; jy < shape.sy; ++jy) {
      for (int jx = 0; jx < shape.sx; ++jx) {
        const float64  weight = shape.wx[jx] * shape.wy[jy] * shape.wz[jz];
        const float64* value  = &field(shape.iz0 + jz, shape.iy0 + jy, shape.ix0 + jx, 0);
        for (int component = 0; component < num_field_components; ++component) {
          result[component] += weight * value[component];
        }
      }
    }
  }
}
///
/// ParticleShape with the stencil size fixed at compile time by the dimensions with extent, for
/// the particle kernels. The weights are the same, and so are the products of weights.
///
template <bool HasZ, bool HasY, bool HasX>
struct StaticShape {
  static constexpr int sz = HasZ ? 3 : 1;
  static constexpr int sy = HasY ? 3 : 1;
  static constexpr int sx = HasX ? 3 : 1;

  int     iz0, iy0, ix0;
  float64 wz[3], wy[3], wx[3];

  StaticShape(const nix::XtensorParticle& particle, const float64 position[3])
  {
    ix0 = axis_shape<HasX>(position[0], particle.xmin, particle.delx, particle.Lbx, wx);
    iy0 = axis_shape<HasY>(position[1], particle.ymin, particle.dely, particle.Lby, wy);
    iz0 = axis_shape<HasZ>(position[2], particle.zmin, particle.delz, particle.Lbz, wz);
  }
};

/// cell-centered field interpolated with a StaticShape
template <bool HasZ, bool HasY, bool HasX>
inline void interpolate_field(const nix::Array4D<float64>&         field,
                              const StaticShape<HasZ, HasY, HasX>& shape,
                              float64                              result[num_field_components])
{
  using Shape           = StaticShape<HasZ, HasY, HasX>;
  const auto&    stride = field.strides();
  const float64* origin =
      field.data() + shape.iz0 * stride[0] + shape.iy0 * stride[1] + shape.ix0 * stride[2];

  for (int component = 0; component < num_field_components; ++component) {
    result[component] = 0;
  }
  for (int jz = 0; jz < Shape::sz; ++jz) {
    for (int jy = 0; jy < Shape::sy; ++jy) {
      for (int jx = 0; jx < Shape::sx; ++jx) {
        const float64  weight = shape.wx[jx] * shape.wy[jy] * shape.wz[jz];
        const float64* value  = origin + jz * stride[0] + jy * stride[1] + jx * stride[2];
        for (int component = 0; component < num_field_components; ++component) {
          result[component] += weight * value[component];
        }
      }
    }
  }
}

///
/// Call function(has_z, has_y, has_x) with std::bool_constant arguments for the given dimensions,
/// so that a particle kernel is compiled for each combination of dimensions with extent.
///
template <typename Function>
decltype(auto) dispatch_dimensions(bool has_z, bool has_y, bool has_x, Function&& function)
{
  const auto with_x = [&](auto z, auto y) -> decltype(auto) {
    return has_x ? function(z, y, std::true_type{}) : function(z, y, std::false_type{});
  };
  const auto with_y = [&](auto z) -> decltype(auto) {
    return has_y ? with_x(z, std::true_type{}) : with_x(z, std::false_type{});
  };
  return has_z ? with_y(std::true_type{}) : with_y(std::false_type{});
}
} // namespace hybrid::engine

#endif
