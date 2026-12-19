// -*- C++ -*-
#include "engine/ohm_bridge.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

TEST_CASE("fluid_to_moment matches legacy combined fluid moment")
{
  const float64 fluid[hybrid::num_fluid_components] = {1.2, 0.3,  -0.2, 0.4,  0.9485643171120767,
                                                       0.8, -0.1, 0.5,  -0.3, 0.6};
  const double  electron_qm                         = -2;
  const double  ion_qm                              = 0.5;
  const double  electron_qm2                        = electron_qm * electron_qm;
  const double  ion_qm2                             = ion_qm * ion_qm;
  float64       m[hybrid::num_moment_components];
  hybrid::engine::fluid_to_moment(fluid, ion_qm, electron_qm, m);
  REQUIRE(m[hybrid::moment_component::density] ==
          Catch::Approx(electron_qm2 * 1.2 + ion_qm2 * 0.8));
  REQUIRE(m[hybrid::moment_component::momentum_x] ==
          Catch::Approx(electron_qm2 * 1.2 * 0.3 + ion_qm2 * 0.8 * (-0.1)));
  REQUIRE(m[hybrid::moment_component::stress_xx] ==
          Catch::Approx(electron_qm * (1.2 * 0.3 * 0.3 + 0.9485643171120767) +
                        ion_qm * (0.8 * (-0.1) * (-0.1) + 0.6)));
  REQUIRE(m[hybrid::moment_component::stress_xy] ==
          Catch::Approx(electron_qm * 1.2 * 0.3 * (-0.2) + ion_qm * 0.8 * (-0.1) * 0.5));
}

TEST_CASE("accelerated fluid + kinetic moment accumulation fills ohm_moment")
{
  constexpr int nz = 3;
  constexpr int ny = 3;
  constexpr int nx = 3;

  nix::Array4D<float64> ohm = xt::zeros<float64>({nz, ny, nx, hybrid::num_moment_components});
  nix::Array5D<float64> kin = xt::zeros<float64>({nz, ny, nx, 2, hybrid::num_moment_components});

  kin(1, 1, 1, 0, hybrid::moment_component::density)    = 0.1;
  kin(1, 1, 1, 0, hybrid::moment_component::momentum_x) = 0.02;
  kin(1, 1, 1, 0, hybrid::moment_component::stress_xx)  = 0.03;
  kin(1, 1, 1, 1, hybrid::moment_component::density)    = 0.2;
  kin(1, 1, 1, 1, hybrid::moment_component::stress_xx)  = 0.04;

  const float64 fluid[hybrid::num_fluid_components] = {1.0, 0.5, 0, 0, 0.3, 0.7, 0.2, 0, 0, 0.4};
  const double  electron_qm                         = -2;
  const double  ion_qm                              = 0.5;
  const float64 kinetic_qm[2]                       = {1.5, -0.25};
  hybrid::engine::accumulate_fluid_moment(fluid, ion_qm, electron_qm, &ohm(1, 1, 1, 0));
  hybrid::engine::accumulate_kinetic_moments(2, &kin(1, 1, 1, 0, 0), kinetic_qm, &ohm(1, 1, 1, 0));

  REQUIRE(ohm(1, 1, 1, hybrid::moment_component::density) ==
          Catch::Approx(4 * 1.0 + 0.25 * 0.7 + 1.5 * 1.5 * 0.1 + 0.25 * 0.25 * 0.2));
  REQUIRE(ohm(1, 1, 1, hybrid::moment_component::momentum_x) ==
          Catch::Approx(4 * 1.0 * 0.5 + 0.25 * 0.7 * 0.2 + 1.5 * 1.5 * 0.02));
  REQUIRE(ohm(1, 1, 1, hybrid::moment_component::momentum_y) == Catch::Approx(0.0));
  REQUIRE(ohm(1, 1, 1, hybrid::moment_component::stress_xx) ==
          Catch::Approx((-2 * (1.0 * 0.5 * 0.5 + 0.3) + 0.5 * (0.7 * 0.2 * 0.2 + 0.4) + 1.5 * 0.03 -
                         0.25 * 0.04)));
}
