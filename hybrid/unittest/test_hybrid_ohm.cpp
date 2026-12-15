// -*- C++ -*-
#include "ohm/hybrid_ohm.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

TEST_CASE("Ohm source constructs cross-B and pressure divergence terms")
{
  const float64 moment[hybrid::num_moment_components]       = {1.2,  0.3,  -0.2, 0.4,  0.12,
                                                               0.10, 0.08, 0.01, 0.02, -0.01};
  const float64 field[hybrid::num_field_components]         = {0.2, -0.3, 0.1, 1.0, 1.1, -0.1};
  const float64 plus_x_plus[hybrid::num_moment_components]  = {1.3,  0.4,  -0.1, 0.5,  0.15,
                                                               0.11, 0.09, 0.02, 0.03, 0.0};
  const float64 plus_x_minus[hybrid::num_moment_components] = {1.1,  0.2,  -0.3, 0.3,  0.09,
                                                               0.09, 0.07, 0.0,  0.01, -0.02};
  const float64 plus_y_plus[hybrid::num_moment_components]  = {1.25, 0.35, -0.15, 0.45, 0.14,
                                                               0.12, 0.10, 0.03,  0.04, 0.01};
  const float64 plus_y_minus[hybrid::num_moment_components] = {1.15, 0.25, -0.25, 0.35, 0.10,
                                                               0.08, 0.06, -0.01, 0.0,  -0.03};
  const float64 plus_z_plus[hybrid::num_moment_components]  = {1.22, 0.32, -0.22, 0.42,  0.13,
                                                               0.11, 0.09, 0.015, 0.025, -0.005};
  const float64 plus_z_minus[hybrid::num_moment_components] = {1.18, 0.28, -0.18, 0.38,  0.11,
                                                               0.09, 0.07, 0.005, 0.015, -0.015};

  float64 src[hybrid::num_ohm_source_components];
  hybrid::engine::construct_ohm_source(moment, field, 20.0, 0.5, 2.0, 4.0, plus_x_plus,
                                       plus_x_minus, plus_y_plus, plus_y_minus, plus_z_plus,
                                       plus_z_minus, src);
  const float64 expected[hybrid::num_ohm_source_components] = {1.2, 0.09225, 0.009749999999999995,
                                                               0.005999999999999998};
  for (int component = 0; component < hybrid::num_ohm_source_components; ++component) {
    REQUIRE(src[component] == Catch::Approx(expected[component]).epsilon(1.0e-12));
  }
}

TEST_CASE("Ohm coefficients match legacy light-speed scaled Laplacian")
{
  const auto coeff = hybrid::compute_ohm_coefficients(20.0, 0.5, 2.0, 4.0);
  REQUIRE(coeff.laplacian_x == Catch::Approx(1600.0));
  REQUIRE(coeff.laplacian_y == Catch::Approx(100.0));
  REQUIRE(coeff.laplacian_z == Catch::Approx(25.0));
  REQUIRE(coeff.diagonal_minus_2_laplacian == Catch::Approx(3450.0));
}

TEST_CASE("Ohm coefficients drop the Laplacian along dimensions without extent")
{
  // two dimensions (x, y)
  const auto xy = hybrid::compute_ohm_coefficients(20.0, 0.5, 2.0, 4.0, true, true, false);
  REQUIRE(xy.laplacian_x == Catch::Approx(1600.0));
  REQUIRE(xy.laplacian_y == Catch::Approx(100.0));
  REQUIRE(xy.laplacian_z == 0.0);
  REQUIRE(xy.diagonal_minus_2_laplacian == Catch::Approx(3400.0));

  // one dimension (x)
  const auto x = hybrid::compute_ohm_coefficients(20.0, 0.5, 2.0, 4.0, true, false, false);
  REQUIRE(x.laplacian_x == Catch::Approx(1600.0));
  REQUIRE(x.laplacian_y == 0.0);
  REQUIRE(x.laplacian_z == 0.0);
  REQUIRE(x.diagonal_minus_2_laplacian == Catch::Approx(3200.0));
}
