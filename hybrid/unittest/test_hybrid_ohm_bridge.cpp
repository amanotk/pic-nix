// -*- C++ -*-
#include "engine/ohm_bridge.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <limits>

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

TEST_CASE("the source of Ohm's law ignores the ghost cells along dimensions without extent")
{
  constexpr int nb = 2;

  const bool has_y      = GENERATE(false, true);
  const bool has_z      = GENERATE(false, true);
  const bool has_dim[3] = {has_z, has_y, true};
  const int  dims[3]    = {has_z ? 3 : 1, has_y ? 4 : 1, 5};
  const auto size       = [&](int dim) { return static_cast<size_t>(dims[dim] + 2 * nb); };

  hybrid::engine::OhmSystem system;
  system.allocate(dims, nb, has_dim);
  nix::Array4D<float64> field =
      xt::zeros<float64>({size(0), size(1), size(2), size_t(hybrid::num_field_components)});

  // stresses linear in x, y and z, and NaN in the ghost cells that nothing may read
  constexpr int     first       = hybrid::moment_component::stress_xx;
  constexpr float64 gradient[3] = {0.3, -0.7, 1.1}; // along x, y and z
  for (int iz = 0; iz < dims[0] + 2 * nb; ++iz) {
    for (int iy = 0; iy < dims[1] + 2 * nb; ++iy) {
      for (int ix = 0; ix < dims[2] + 2 * nb; ++ix) {
        const bool unused = (!has_z && iz != nb) || (!has_y && iy != nb);
        for (int c = first; c < hybrid::num_moment_components; ++c) {
          system.moment(iz, iy, ix, c) =
              unused ? std::numeric_limits<float64>::quiet_NaN()
                     : (c + 1) * (gradient[0] * ix + gradient[1] * iy + gradient[2] * iz);
        }
      }
    }
  }
  system.compute_source(field, 1.0, 0.5, 0.25, 2.0);

  const float64 ddx = gradient[0] / 0.5;
  const float64 ddy = has_y ? gradient[1] / 0.25 : 0;
  const float64 ddz = has_z ? gradient[2] / 2.0 : 0;

  namespace mc              = hybrid::moment_component;
  const float64 expected[3] = {
      (mc::stress_xx + 1) * ddx + (mc::stress_xy + 1) * ddy + (mc::stress_zx + 1) * ddz,
      (mc::stress_xy + 1) * ddx + (mc::stress_yy + 1) * ddy + (mc::stress_yz + 1) * ddz,
      (mc::stress_zx + 1) * ddx + (mc::stress_yz + 1) * ddy + (mc::stress_zz + 1) * ddz};
  for (int iz = nb; iz < nb + dims[0]; ++iz) {
    for (int iy = nb; iy < nb + dims[1]; ++iy) {
      for (int ix = nb; ix < nb + dims[2]; ++ix) {
        for (int c = 0; c < 3; ++c) {
          REQUIRE(system.source(iz, iy, ix, hybrid::current_component::current_x + c) ==
                  Catch::Approx(expected[c]).margin(1.0e-12));
        }
      }
    }
  }
}
