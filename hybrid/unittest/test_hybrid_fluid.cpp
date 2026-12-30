// -*- C++ -*-
#include "engine/fluid_primitives.hpp"
#include "test_hybrid_units.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

namespace
{
constexpr double tolerance = 1.0e-13;
constexpr double entropy   = 0.7;

// Gaussian test values, converted with test_hybrid_units.hpp
using hybrid_test::charge_scale;
using hybrid_test::field_scale;
using hybrid_test::scaled;

hybrid::engine::FluidParameters parameters()
{
  return {20.0, 5.0 / 3.0, -2.0 * charge_scale, 1.0 * charge_scale};
}
} // namespace

TEST_CASE("fluid primitive and conservative states round trip")
{
  auto    params                              = parameters();
  float64 fluid[hybrid::num_fluid_components] = {1.2, 0.3, -0.2, 0.4, 0, 0.8, -0.1, 0.5, -0.3, 0.6};
  fluid[4] = entropy * std::pow(fluid[0], params.adiabatic_index);
  const float64 gaussian_field[hybrid::num_field_components]   = {0.2, -0.3, 0.1, 1.1, -0.7, 0.4};
  const float64 gaussian_curl_b[hybrid::num_vector_components] = {0.08, -0.04, 0.03};
  const auto    field  = scaled(gaussian_field, field_scale);
  const auto    curl_b = scaled(gaussian_curl_b, charge_scale);
  float64       conserved[hybrid::num_conserved_components];
  hybrid::engine::conservative(fluid, field, params, conserved);
  const float64 expected_conserved[hybrid::num_conserved_components] = {
      2.0, 0.27999999999999997, 0.16000000000000003, 0.24, 2.7108535242058465};
  for (int component = 0; component < hybrid::num_conserved_components; ++component) {
    REQUIRE(conserved[component] ==
            Catch::Approx(expected_conserved[component]).epsilon(tolerance));
  }

  const float64 gaussian_current[hybrid::num_current_components] = {
      1.5999999999999996, 0.8799999999999999, -0.9199999999999999, 1.23};
  const auto current = scaled(gaussian_current, charge_scale);
  float64    recovered[hybrid::num_fluid_components];
  hybrid::engine::primitive(expected_conserved, field, curl_b, current, entropy, params, recovered);
  for (int component = 0; component < hybrid::num_fluid_components; ++component) {
    REQUIRE(recovered[component] == Catch::Approx(fluid[component]).epsilon(tolerance));
  }
}

TEST_CASE("standard hybrid primitive recovery leaves the ion fluid inactive")
{
  auto params                                                    = parameters();
  params.ion_charge_to_mass                                      = 0;
  const float64 conserved[hybrid::num_conserved_components]      = {3, 1.7, -2.1, 0.9, 5};
  const float64 field[hybrid::num_field_components]              = {};
  const float64 curl_b[hybrid::num_vector_components]            = {};
  const float64 gaussian_current[hybrid::num_current_components] = {4, 0.8, -0.4, 0.2};
  const auto    current = scaled(gaussian_current, charge_scale);
  float64       fluid[hybrid::num_fluid_components];
  hybrid::engine::primitive(conserved, field, curl_b, current, entropy, params, fluid);
  for (int component = 5; component < 9; ++component) {
    REQUIRE(fluid[component] == 0);
  }
  REQUIRE(fluid[9] == Catch::Approx(1.0759718605778539).epsilon(tolerance));
}

TEST_CASE("electron fluid without an ion fluid matches the primitive recovery")
{
  auto params                                                    = parameters();
  params.ion_charge_to_mass                                      = 0;
  const float64 conserved[hybrid::num_conserved_components]      = {3, 1.7, -2.1, 0.9, 5};
  const float64 field[hybrid::num_field_components]              = {};
  const float64 gaussian_curl_b[hybrid::num_vector_components]   = {0.08, -0.04, 0.03};
  const float64 gaussian_current[hybrid::num_current_components] = {4, 0.8, -0.4, 0.2};
  const auto    curl_b  = scaled(gaussian_curl_b, charge_scale);
  const auto    current = scaled(gaussian_current, charge_scale);

  float64 expected[hybrid::num_fluid_components];
  float64 fluid[hybrid::num_fluid_components];
  hybrid::engine::primitive(conserved, field, curl_b, current, entropy, params, expected);
  hybrid::engine::electron_fluid(current, curl_b, entropy, params, fluid);
  for (int component = 0; component < 5; ++component) {
    REQUIRE(fluid[component] == Catch::Approx(expected[component]).epsilon(tolerance));
  }
  for (int component = 5; component < hybrid::num_fluid_components; ++component) {
    REQUIRE(fluid[component] == 0);
  }
}

TEST_CASE("fluid RHS gives the Lorentz force and the electric work")
{
  const auto    params                                           = parameters();
  const float64 gaussian_field[hybrid::num_field_components]     = {1, 2, -1, 1.5, 0.25, 0.25};
  const float64 gaussian_current[hybrid::num_current_components] = {0.4, -0.2, 0.3, -0.5};
  const auto    field   = scaled(gaussian_field, field_scale);
  const auto    current = scaled(gaussian_current, charge_scale);
  float64       rhs[hybrid::num_conserved_components];
  hybrid::engine::fluid_rhs(0.2, field, current, params, rhs);
  REQUIRE(rhs[0] == 0);
  REQUIRE(rhs[1] == Catch::Approx(-0.08200000000000002));
  REQUIRE(rhs[2] == Catch::Approx(-0.15300000000000002));
  REQUIRE(rhs[3] == Catch::Approx(0.08500000000000002));
  REQUIRE(rhs[4] == Catch::Approx(-0.18));
}

TEST_CASE("directional fluid flux rotates consistently")
{
  const auto    params                              = parameters();
  const float64 fluid[hybrid::num_fluid_components] = {1.2, 0.3,  -0.2, 0.4,  0.9485643171120767,
                                                       0.8, -0.1, 0.5,  -0.3, 0.6};
  const float64 gaussian_field[hybrid::num_field_components]  = {0.2, -0.3, 0.1, 1.1, -0.7, 0.4};
  const auto    field                                         = scaled(gaussian_field, field_scale);
  const float64 expected[3][hybrid::num_conserved_components] = {
      {0.27999999999999997, 1.6422826250792113, -0.05072534690962029, 0.132985912519783,
       0.52004576628811},
      {0.16000000000000003, -0.05072534690962029, 1.8315784045922936, -0.19371830796713466,
       0.35866432437153023},
      {0.24, 0.132985912519783, -0.19371830796713466, 1.8738389702024563, 0.8285587089866779}};
  float64 flux[hybrid::num_conserved_components];
  for (int direction = 0; direction < 3; ++direction) {
    hybrid::engine::physical_flux(direction, fluid, field, params, flux);
    for (int component = 0; component < hybrid::num_conserved_components; ++component) {
      REQUIRE(flux[component] == Catch::Approx(expected[direction][component]).epsilon(tolerance));
    }
  }

  hybrid::engine::physical_flux(0, fluid, field, params, flux);
  REQUIRE(flux[0] == Catch::Approx(fluid[5] * fluid[6] + fluid[0] * fluid[1]).margin(1.0e-14));
  REQUIRE_THROWS_AS(hybrid::engine::physical_flux(3, fluid, field, params, flux),
                    std::out_of_range);
}
