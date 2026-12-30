// -*- C++ -*-

#include "filter.hpp"
#include "nix.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <random>

using namespace nix::typedefs;
using nix::filter::binomial_pass;
using nix::filter::Innermost;

namespace
{
using Dims = std::array<int, 3>;
using Bool = std::array<bool, 3>;

/// a grid with one ghost cell on each side of the active dimensions
struct Grid {
  Bool                  active;
  Dims                  lb;
  Dims                  ub;
  nix::Array3D<float64> data;
  nix::Array3D<float64> scratch;

  Grid(const Bool& active, int size) : active(active)
  {
    std::array<size_t, 3> shape;
    for (int dim = 0; dim < 3; ++dim) {
      lb[dim]    = active[dim] ? 1 : 0;
      ub[dim]    = active[dim] ? size : 0;
      shape[dim] = active[dim] ? size + 2 : 1;
    }
    data.resize(shape);
    scratch.resize(shape);
    data.fill(0);
    scratch.fill(0);
  }

  void pass(Innermost innermost = Innermost::X)
  {
    const auto value = [&](int iz, int iy, int ix) -> float64& { return data(iz, iy, ix); };
    if (innermost == Innermost::X) {
      binomial_pass(active, scratch, lb, ub, value);
    } else {
      binomial_pass<Innermost::Z>(active, scratch, lb, ub, value);
    }
  }

  template <typename T_function>
  void for_each_cell(T_function&& function) const
  {
    for (int iz = lb[0]; iz <= ub[0]; ++iz) {
      for (int iy = lb[1]; iy <= ub[1]; ++iy) {
        for (int ix = lb[2]; ix <= ub[2]; ++ix) {
          function(iz, iy, ix);
        }
      }
    }
  }
};

const std::array<Bool, 4>      all_active    = {Bool{false, false, true}, Bool{false, true, true},
                                                Bool{true, true, true}, Bool{true, false, true}};
const std::array<Innermost, 2> all_innermost = {Innermost::X, Innermost::Z};
} // namespace

TEST_CASE("binomial filter spreads an impulse with the 1-2-1 weights")
{
  for (const auto& active : all_active) {
    for (const auto innermost : all_innermost) {
      Grid       grid(active, 5);
      const Dims center = {active[0] ? 3 : 0, active[1] ? 3 : 0, active[2] ? 3 : 0};

      grid.data(center[0], center[1], center[2]) = 1;
      grid.pass(innermost);

      grid.for_each_cell([&](int iz, int iy, int ix) {
        const Dims index    = {iz, iy, ix};
        float64    expected = 1;
        for (int dim = 0; dim < 3; ++dim) {
          const int distance = std::abs(index[dim] - center[dim]);
          expected *= !active[dim] ? 1 : distance == 0 ? 0.5 : distance == 1 ? 0.25 : 0;
        }
        REQUIRE(grid.data(iz, iy, ix) == expected);
      });
    }
  }
}

TEST_CASE("binomial filter keeps a uniform value and removes the grid-scale oscillation")
{
  for (const auto& active : all_active) {
    Grid grid(active, 4);
    for (int iz = 0; iz < static_cast<int>(grid.data.shape()[0]); ++iz) {
      for (int iy = 0; iy < static_cast<int>(grid.data.shape()[1]); ++iy) {
        for (int ix = 0; ix < static_cast<int>(grid.data.shape()[2]); ++ix) {
          grid.data(iz, iy, ix) = 3 + (ix % 2 == 0 ? 1 : -1);
        }
      }
    }
    grid.pass();
    grid.for_each_cell([&](int iz, int iy, int ix) { REQUIRE(grid.data(iz, iy, ix) == 3); });
  }
}

TEST_CASE("binomial filter leaves the ghost cells and the other components unchanged")
{
  nix::Array4D<float64> data;
  nix::Array3D<float64> scratch;
  data.resize({1, 1, 6, 2});
  scratch.resize({1, 1, 6});
  for (int ix = 0; ix < 6; ++ix) {
    data(0, 0, ix, 0) = ix * ix;
    data(0, 0, ix, 1) = ix * ix;
  }

  binomial_pass({false, false, true}, scratch, {0, 0, 1}, {0, 0, 4},
                [&](int iz, int iy, int ix) -> float64& { return data(iz, iy, ix, 1); });

  for (int ix = 0; ix < 6; ++ix) {
    const bool filtered = ix >= 1 && ix <= 4;
    REQUIRE(data(0, 0, ix, 0) == ix * ix);
    REQUIRE(data(0, 0, ix, 1) == ix * ix + (filtered ? 0.5 : 0));
  }
}

TEST_CASE("binomial filter does not depend on the order of the sum beyond the round-off error")
{
  std::mt19937                            engine(1);
  std::uniform_real_distribution<float64> uniform(1, 2);
  for (const auto& active : all_active) {
    Grid first(active, 6);
    for (auto& value : first.data) {
      value = uniform(engine);
    }
    Grid second = first;
    first.pass(Innermost::X);
    second.pass(Innermost::Z);
    first.for_each_cell([&](int iz, int iy, int ix) {
      REQUIRE(first.data(iz, iy, ix) == Catch::Approx(second.data(iz, iy, ix)).epsilon(1.0e-14));
    });
  }
}
