// -*- C++ -*-
#include "engine/entropy.hpp"
#include "hybrid_chunk.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

namespace
{
constexpr int size = 5; // cells along each direction, with two ghost cells around the center

const hybrid::engine::GridSpacing spacing = {0.5, 0.25, 2.0};

/// entropy increment of the center cell for the entropy K_e(iz, iy, ix) and the electron velocity
template <typename F>
float64 center_increment(F&& entropy_at, const float64 (&velocity)[3], float64 delt)
{
  nix::Array4D<float64> entropy;
  nix::Array4D<float64> fluid;
  entropy.resize({size, size, size, 1});
  fluid.resize({size, size, size, hybrid::num_fluid_components});
  fluid.fill(0);
  for (int iz = 0; iz < size; ++iz) {
    for (int iy = 0; iy < size; ++iy) {
      for (int ix = 0; ix < size; ++ix) {
        entropy(iz, iy, ix, 0) = entropy_at(iz, iy, ix);
        for (int dir = 0; dir < 3; ++dir) {
          fluid(iz, iy, ix, hybrid::fluid_component::electron_velocity_x + dir) = velocity[dir];
        }
      }
    }
  }
  return hybrid::engine::entropy_increment(entropy, fluid, 2, 2, 2, {1, 1, 1}, spacing, delt);
}
} // namespace

TEST_CASE("a uniform electron entropy does not change")
{
  const float64 velocity[3] = {0.3, -1.7, 2.9};
  for (const float64 value : {0.0, 0.1, 1.0 / 3.0, 7.0e+5}) {
    REQUIRE(center_increment([&](int, int, int) { return value; }, velocity, 0.01) == 0);
  }
}

TEST_CASE("the electron entropy is advected with the electron velocity")
{
  // a linear profile is reconstructed exactly, so the increment is -dt u . grad K_e
  const float64 delt = 0.01;
  const auto profile = [](int iz, int iy, int ix) { return 10.0 + 1.0 * ix + 2.0 * iy - 0.5 * iz; };
  const float64 gradient[3] = {1.0 / spacing.x, 2.0 / spacing.y, -0.5 / spacing.z};
  for (const float64 sign : {1.0, -1.0}) {
    const float64 velocity[3] = {sign * 0.3, sign * -0.2, sign * 0.7};
    const float64 expected =
        -delt * (velocity[0] * gradient[0] + velocity[1] * gradient[1] + velocity[2] * gradient[2]);
    REQUIRE(center_increment(profile, velocity, delt) == Catch::Approx(expected).epsilon(1.0e-12));
  }
}

TEST_CASE("the electron entropy takes the upwind side of a jump")
{
  // a jump below the center cell changes it only for a flow from below
  const auto    jump        = [](int, int, int ix) { return ix < 2 ? 1.0 : 2.0; };
  const float64 upward[3]   = {0.4, 0, 0};
  const float64 downward[3] = {-0.4, 0, 0};
  REQUIRE(center_increment(jump, upward, 0.1) ==
          Catch::Approx(-0.4 * 0.1 / spacing.x * (2.0 - 1.0)));
  REQUIRE(center_increment(jump, downward, 0.1) == 0);
}

TEST_CASE("HybridChunk derives the electron entropy from the electron fluid")
{
  const float64       gamma     = 5.0 / 3.0;
  const int           offset[3] = {0, 0, 0};
  const int           global[3] = {1, 1, 4};
  nix::json           config    = {{"Ns", 0}, {"cc", 10.0}, {"gamma", gamma}, {"delh", 1.0}};
  hybrid::HybridChunk chunk({1, 1, 4}, {false, false, true});
  chunk.set_global_context(offset, global);
  chunk.setup(config);

  auto data = chunk.state();
  for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
    data.fluid(data.Lbz, data.Lby, ix, hybrid::fluid_component::electron_density)  = 0.1 * ix;
    data.fluid(data.Lbz, data.Lby, ix, hybrid::fluid_component::electron_pressure) = 0.5;
  }
  REQUIRE(chunk.initialize_electron_entropy());
  for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
    REQUIRE(data.electron_entropy(data.Lbz, data.Lby, ix, 0) ==
            Catch::Approx(0.5 / std::pow(0.1 * ix, gamma)));
  }

  float64& density =
      data.fluid(data.Lbz, data.Lby, data.Lbx, hybrid::fluid_component::electron_density);
  float64& pressure =
      data.fluid(data.Lbz, data.Lby, data.Lbx, hybrid::fluid_component::electron_pressure);
  pressure = -0.1;
  REQUIRE_FALSE(chunk.initialize_electron_entropy());
  pressure = 0;
  REQUIRE(chunk.initialize_electron_entropy()); // cold electrons
  density = 0;
  REQUIRE_FALSE(chunk.initialize_electron_entropy());
}
