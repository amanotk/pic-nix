// -*- C++ -*-
#ifndef _HYBRID_ENGINE_INTERPOLATION_HPP_
#define _HYBRID_ENGINE_INTERPOLATION_HPP_

#include "hybrid.hpp"
#include "nix/array_types.hpp"
#include "nix/primitives.hpp"
#include "nix/xtensor/xtensor_particle.hpp"

#include <stdexcept>
#include <type_traits>

namespace hybrid::engine
{
///
/// Stencil of the shape function of an order along one dimension of the cell-centered grid. The
/// cell of a particle is that of XtensorParticle::count(): the nearest cell for an even order, and
/// for an odd one, whose cells are shifted by half a cell, the upper of the two cells whose centers
/// enclose the particle.
///
template <int Order>
struct ShapeStencil {
  static constexpr bool is_odd = Order % 2 == 1;
  static constexpr int  size   = Order + 1;        ///< number of points
  static constexpr int  first  = -(Order + 1) / 2; ///< first point relative to the cell

  /// position to which the weights of nix::primitives::shape_mc refer, from the lower face of the
  /// cell in units of the cell size
  static constexpr float64 center = is_odd ? -0.5 : 0.5;
};

///
/// First cell of the stencil along one dimension of the grid starting at xmin with spacing delta,
/// and its weights w (the single cell lb with weight one without extent).
///
template <int Order, bool HasDim>
inline int axis_shape(float64 x, float64 xmin, float64 delta, int lb, float64 w[])
{
  if constexpr (HasDim) {
    using Stencil       = ShapeStencil<Order>;
    const float64 rdx   = 1 / delta;
    const float64 lower = Stencil::is_odd ? xmin - 0.5 * delta : xmin;
    const int     i     = nix::primitives::digitize(x, lower, rdx);
    nix::primitives::shape_mc<Order>(x, xmin + (i + Stencil::center) * delta, rdx, w);
    return lb + i + Stencil::first;
  } else {
    w[0] = 1;
    return lb;
  }
}

///
/// Shape function of a particle on the cell-centered grid, with the stencil size fixed at compile
/// time by the order and the dimensions with extent. Along each dimension the stencil starts at
/// index i0 with the weights w; a dimension without extent has the single cell Lb with weight one.
///
template <int Order, bool HasZ, bool HasY, bool HasX>
struct ParticleShape {
  static constexpr int sz = HasZ ? Order + 1 : 1;
  static constexpr int sy = HasY ? Order + 1 : 1;
  static constexpr int sx = HasX ? Order + 1 : 1;

  int     iz0, iy0, ix0;
  float64 wz[Order + 1], wy[Order + 1], wx[Order + 1];

  ParticleShape(const nix::XtensorParticle& particle, const float64 position[3])
  {
    ix0 = axis_shape<Order, HasX>(position[0], particle.xmin, particle.delx, particle.Lbx, wx);
    iy0 = axis_shape<Order, HasY>(position[1], particle.ymin, particle.dely, particle.Lby, wy);
    iz0 = axis_shape<Order, HasZ>(position[2], particle.zmin, particle.delz, particle.Lbz, wz);
  }
};

/// cell-centered field interpolated with the shape of a particle
template <int Order, bool HasZ, bool HasY, bool HasX>
inline void interpolate_field(const nix::Array4D<float64>&                  field,
                              const ParticleShape<Order, HasZ, HasY, HasX>& shape,
                              float64 result[num_field_components])
{
  using Shape           = ParticleShape<Order, HasZ, HasY, HasX>;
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

///
/// Call function(order, has_z, has_y, has_x) as dispatch_dimensions(), with the order of the shape
/// function as a std::integral_constant
///
template <typename Function>
void dispatch_shape(int order, bool has_z, bool has_y, bool has_x, Function&& function)
{
  const auto with_order = [&](auto n) {
    dispatch_dimensions(has_z, has_y, has_x, [&](auto z, auto y, auto x) { function(n, z, y, x); });
  };
  switch (order) {
  case 1:
    return with_order(std::integral_constant<int, 1>{});
  case 2:
    return with_order(std::integral_constant<int, 2>{});
  case 3:
    return with_order(std::integral_constant<int, 3>{});
  case 4:
    return with_order(std::integral_constant<int, 4>{});
  default:
    throw std::invalid_argument("Hybrid shape function must be of order 1, 2, 3 or 4");
  }
}
} // namespace hybrid::engine

#endif
