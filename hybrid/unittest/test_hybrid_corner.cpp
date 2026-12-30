// -*- C++ -*-
#include "engine/corner.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <random>

namespace
{
using hybrid::engine::CornerOperator;
using hybrid::engine::GridSpacing;
using Array = nix::Array4D<float64>;

constexpr GridSpacing spacing = {0.1, 0.13, 0.17};
constexpr int         size    = 6;

/// a periodic grid with one ghost cell on each side of the active dimensions
template <typename Operator>
struct Grid {
  static constexpr std::array<int, 3> n = {Operator::nz, Operator::ny, Operator::nx};

  static constexpr int lower(int dim)
  {
    return n[dim];
  }

  static constexpr int upper(int dim)
  {
    return n[dim] == 1 ? size : 0;
  }

  static Array make_array()
  {
    Array                 array;
    std::array<size_t, 4> shape = {1, 1, 1, 3};
    for (int dim = 0; dim < 3; ++dim) {
      shape[dim] = n[dim] == 1 ? size + 2 : 1;
    }
    array.resize(shape);
    array.fill(0);
    return array;
  }

  /// function(iz, iy, ix) for the cells, and for the ghost cells below them if ghost is 1
  template <typename Function>
  static void for_each(int ghost, Function&& function)
  {
    for (int iz = lower(0) - ghost * n[0]; iz <= upper(0); ++iz) {
      for (int iy = lower(1) - ghost * n[1]; iy <= upper(1); ++iy) {
        for (int ix = lower(2) - ghost * n[2]; ix <= upper(2); ++ix) {
          function(iz, iy, ix);
        }
      }
    }
  }

  static void set_periodic(Array& array)
  {
    const auto wrap = [](int i, int dim) {
      return n[dim] == 0 ? 0 : i == 0 ? size : i == size + 1 ? 1 : i;
    };
    const Array copy = array;
    for (int iz = 0; iz < static_cast<int>(array.shape()[0]); ++iz) {
      for (int iy = 0; iy < static_cast<int>(array.shape()[1]); ++iy) {
        for (int ix = 0; ix < static_cast<int>(array.shape()[2]); ++ix) {
          for (int c = 0; c < 3; ++c) {
            array(iz, iy, ix, c) = copy(wrap(iz, 0), wrap(iy, 1), wrap(ix, 2), c);
          }
        }
      }
    }
  }

  static Array make_random(int seed)
  {
    std::mt19937                      engine(seed);
    std::normal_distribution<float64> normal(0, 1);
    auto                              array = make_array();
    for (auto& value : array) {
      value = normal(engine);
    }
    set_periodic(array);
    return array;
  }
};
} // namespace

#define CORNER_OPERATORS                                                                           \
  (CornerOperator<false, false, true>), (CornerOperator<false, true, true>),                       \
      (CornerOperator<true, false, true>), (CornerOperator<true, true, true>)

TEMPLATE_TEST_CASE("corner operators are exact for a linear field", "[corner]", CORNER_OPERATORS)
{
  using Operator = TestType;
  using G        = Grid<Operator>;

  // V_c = value[c] + slope[c][d] * x_d, with x_d the coordinate along x, y, z
  constexpr float64 value[3]    = {0.3, -0.7, 1.1};
  constexpr float64 slope[3][3] = {{0.2, -0.5, 0.9}, {1.3, 0.4, -0.6}, {-0.8, 0.7, 0.1}};
  constexpr float64 h[3]        = {spacing.x, spacing.y, spacing.z};
  constexpr int     active[3]   = {Operator::nx, Operator::ny, Operator::nz};

  // shift is 0 at the cell centers and 1/2 at the corners
  const auto field = [&](int iz, int iy, int ix, float64 shift, int c) {
    const int index[3] = {ix, iy, iz};
    float64   result   = value[c];
    for (int d = 0; d < 3; ++d) {
      result += active[d] * slope[c][d] * (index[d] + shift) * h[d];
    }
    return result;
  };
  const auto derivative = [&](int d, int c) { return active[d] * slope[c][d]; };

  auto center = G::make_array();
  auto corner = G::make_array();
  for (int iz = 0; iz < static_cast<int>(center.shape()[0]); ++iz) {
    for (int iy = 0; iy < static_cast<int>(center.shape()[1]); ++iy) {
      for (int ix = 0; ix < static_cast<int>(center.shape()[2]); ++ix) {
        for (int c = 0; c < 3; ++c) {
          center(iz, iy, ix, c) = field(iz, iy, ix, 0, c);
          corner(iz, iy, ix, c) = field(iz, iy, ix, 0.5, c);
        }
      }
    }
  }

  const float64 curl[3] = {derivative(1, 2) - derivative(2, 1), derivative(2, 0) - derivative(0, 2),
                           derivative(0, 1) - derivative(1, 0)};
  const float64 divergence = derivative(0, 0) + derivative(1, 1) + derivative(2, 2);
  const auto    near       = [](float64 x) { return Catch::Approx(x).margin(1.0e-13); };

  G::for_each(0, [&](int iz, int iy, int ix) {
    float64 at_corner[3];
    float64 at_center[3];
    Operator::curl_at_corner(center, iz, iy, ix, 0, spacing, at_corner);
    Operator::curl_at_center(corner, iz, iy, ix, 0, spacing, at_center);
    for (int c = 0; c < 3; ++c) {
      REQUIRE(at_corner[c] == near(curl[c]));
      REQUIRE(at_center[c] == near(curl[c]));
      REQUIRE(Operator::center_to_corner(center, iz, iy, ix, c) == near(corner(iz, iy, ix, c)));
      REQUIRE(Operator::corner_to_center(corner, iz, iy, ix, c) == near(center(iz, iy, ix, c)));
    }
    REQUIRE(Operator::divergence_at_center(corner, iz, iy, ix, 0, spacing) == near(divergence));
  });
}

TEMPLATE_TEST_CASE("Faraday's law keeps div B zero at the cell centers", "[corner]",
                   CORNER_OPERATORS)
{
  using Operator = TestType;
  using G        = Grid<Operator>;

  // B from a random vector potential, then advanced with random electric fields
  auto magnetic = G::make_array();
  for (int step = 0; step < 50; ++step) {
    const auto electric = G::make_random(step);
    G::for_each(1, [&](int iz, int iy, int ix) {
      float64 curl[3];
      Operator::curl_at_corner(electric, iz, iy, ix, 0, spacing, curl);
      for (int c = 0; c < 3; ++c) {
        magnetic(iz, iy, ix, c) -= curl[c];
      }
    });
  }

  float64 divergence = 0;
  float64 scale      = 0;
  G::for_each(0, [&](int iz, int iy, int ix) {
    divergence = std::max(
        divergence, std::abs(Operator::divergence_at_center(magnetic, iz, iy, ix, 0, spacing)));
    for (int c = 0; c < 3; ++c) {
      scale = std::max(scale, std::abs(magnetic(iz, iy, ix, c)) / spacing.x);
    }
  });
  REQUIRE(scale > 0);
  REQUIRE(divergence < 1.0e-13 * scale);
}

TEMPLATE_TEST_CASE("the two curls are adjoint on a periodic grid", "[corner]", CORNER_OPERATORS)
{
  using Operator = TestType;
  using G        = Grid<Operator>;

  // the sums of B . rot E over the corners and of E . rot B over the centers are equal, so that
  // the energy that leaves the magnetic field is the work J . E
  const auto electric = G::make_random(1);
  const auto magnetic = G::make_random(2);
  float64    corners  = 0;
  float64    centers  = 0;
  float64    scale    = 0;
  G::for_each(0, [&](int iz, int iy, int ix) {
    float64 rot_e[3];
    float64 rot_b[3];
    Operator::curl_at_corner(electric, iz, iy, ix, 0, spacing, rot_e);
    Operator::curl_at_center(magnetic, iz, iy, ix, 0, spacing, rot_b);
    for (int c = 0; c < 3; ++c) {
      corners += magnetic(iz, iy, ix, c) * rot_e[c];
      centers += electric(iz, iy, ix, c) * rot_b[c];
      scale += std::abs(magnetic(iz, iy, ix, c) * rot_e[c]);
    }
  });
  REQUIRE(scale > 0);
  REQUIRE(std::abs(corners - centers) < 1.0e-13 * scale);
}
