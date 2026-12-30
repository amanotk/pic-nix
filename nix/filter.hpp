// -*- C++ -*-
#ifndef _FILTER_HPP_
#define _FILTER_HPP_

#include "array_types.hpp"
#include "nix.hpp"

#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

NIX_NAMESPACE_BEGIN

namespace filter
{
///
/// Dimension that varies fastest when the points of the filter are summed. The order changes the
/// result at the level of the round-off error.
///
enum class Innermost { X, Z };

namespace detail
{
struct Point {
  int     dz;
  int     dy;
  int     dx;
  float64 weight;
};

/// points and weights of the 1-2-1 filter: (1/4, 1/2, 1/4) along each active dimension
template <bool ActiveZ, bool ActiveY, bool ActiveX, Innermost Inner>
constexpr auto make_binomial_stencil()
{
  constexpr int     nz             = ActiveZ ? 1 : 0;
  constexpr int     ny             = ActiveY ? 1 : 0;
  constexpr int     nx             = ActiveX ? 1 : 0;
  constexpr float64 coefficient[3] = {0.25, 0.5, 0.25};

  std::array<Point, (2 * nz + 1) * (2 * ny + 1) * (2 * nx + 1)> points{};

  for (int dz = -nz; dz <= nz; ++dz) {
    for (int dy = -ny; dy <= ny; ++dy) {
      for (int dx = -nx; dx <= nx; ++dx) {
        const int iz = dz + nz;
        const int iy = dy + ny;
        const int ix = dx + nx;
        const int n  = Inner == Innermost::X ? (iz * (2 * ny + 1) + iy) * (2 * nx + 1) + ix
                                             : (ix * (2 * ny + 1) + iy) * (2 * nz + 1) + iz;

        const float64 weight_z = ActiveZ ? coefficient[dz + 1] : 1;
        const float64 weight_y = ActiveY ? coefficient[dy + 1] : 1;
        const float64 weight_x = ActiveX ? coefficient[dx + 1] : 1;

        points[n] = Point{dz, dy, dx, weight_z * weight_y * weight_x};
      }
    }
  }
  return points;
}

template <bool ActiveZ, bool ActiveY, bool ActiveX, Innermost Inner>
struct BinomialStencil {
  static constexpr auto points = make_binomial_stencil<ActiveZ, ActiveY, ActiveX, Inner>();

  template <typename T_value>
  static float64 apply(T_value& value, int iz, int iy, int ix)
  {
    return apply(value, iz, iy, ix, std::make_index_sequence<points.size()>{});
  }

  template <typename T_value, std::size_t... N>
  static float64 apply(T_value& value, int iz, int iy, int ix, std::index_sequence<N...>)
  {
    float64 sum = 0;
    ((sum += points[N].weight * value(iz + points[N].dz, iy + points[N].dy, ix + points[N].dx)),
     ...);
    return sum;
  }
};

template <typename T_stencil, typename T_value>
void binomial_pass(Array3D<float64>& scratch, const std::array<int, 3>& lb,
                   const std::array<int, 3>& ub, T_value& value)
{
  for (int iz = lb[0]; iz <= ub[0]; ++iz) {
    for (int iy = lb[1]; iy <= ub[1]; ++iy) {
      for (int ix = lb[2]; ix <= ub[2]; ++ix) {
        scratch(iz, iy, ix) = T_stencil::apply(value, iz, iy, ix);
      }
    }
  }
  for (int iz = lb[0]; iz <= ub[0]; ++iz) {
    for (int iy = lb[1]; iy <= ub[1]; ++iy) {
      for (int ix = lb[2]; ix <= ub[2]; ++ix) {
        value(iz, iy, ix) = scratch(iz, iy, ix);
      }
    }
  }
}
} // namespace detail

///
/// One pass of the 1-2-1 binomial filter on one component of a grid quantity, in place.
///
/// @param active   dimensions {z, y, x} to filter; the others need no ghost cells
/// @param scratch  work array with the grid shape [z, y, x]
/// @param lb       first cell to filter {z, y, x}
/// @param ub       last cell to filter {z, y, x} (inclusive)
/// @param value    callable (iz, iy, ix) that returns a reference to the component in a cell
///
/// It reads one cell beyond the range along the active dimensions, so the ghost cells have to be
/// set before every pass.
///
template <Innermost Inner = Innermost::X, typename T_value>
void binomial_pass(const std::array<bool, 3>& active, Array3D<float64>& scratch,
                   const std::array<int, 3>& lb, const std::array<int, 3>& ub, T_value&& value)
{
  // choose the compile-time version for the active dimensions
  const auto run = [&](auto z, auto y, auto x) {
    using Stencil =
        detail::BinomialStencil<decltype(z)::value, decltype(y)::value, decltype(x)::value, Inner>;
    detail::binomial_pass<Stencil>(scratch, lb, ub, value);
  };
  const auto run_x = [&](auto z, auto y) {
    active[2] ? run(z, y, std::true_type{}) : run(z, y, std::false_type{});
  };
  const auto run_yx = [&](auto z) {
    active[1] ? run_x(z, std::true_type{}) : run_x(z, std::false_type{});
  };
  active[0] ? run_yx(std::true_type{}) : run_yx(std::false_type{});
}
} // namespace filter

NIX_NAMESPACE_END

#endif
