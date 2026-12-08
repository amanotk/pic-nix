// -*- C++ -*-
#include "engine/fluid_primitives.hpp"
#include "engine/mc2.hpp"
#include "test_hybrid_units.hpp"

#include <algorithm>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

namespace
{
constexpr double tolerance = 1.0e-13;

hybrid::engine::FluidParameters fluid_params()
{
  return {20.0, 5.0 / 3.0, -2.0, 1.0, 0.7};
}
} // namespace

TEST_CASE("PCC2 conservative update and average follow the uniform trajectory")
{
  const float64 accepted_fluid[hybrid::num_fluid_components] = {
      1.2, 0.3, -0.2, 0.4, 0.9485643171120767, 0.8, -0.1, 0.5, -0.3, 0.6};
  // Gaussian test values, converted with test_hybrid_units.hpp
  using hybrid_test::charge_scale;
  using hybrid_test::field_scale;
  const float64 gaussian_accepted[hybrid::num_field_components]  = {0.2, -0.3, 0.1, 1.1, -0.7, 0.4};
  const float64 gaussian_forcing[hybrid::num_field_components]   = {0.2, -0.3, 0.1, 1.3, -0.8, 0.7};
  const float64 gaussian_current[hybrid::num_current_components] = {0.4, -0.2, 0.3, -0.5};
  const auto    accepted_field = hybrid_test::scaled(gaussian_accepted, field_scale);
  const auto    forcing_field  = hybrid_test::scaled(gaussian_forcing, field_scale);
  const auto    current        = hybrid_test::scaled(gaussian_current, charge_scale);
  auto          params         = fluid_params();
  params.electron_charge_to_mass *= charge_scale;
  params.ion_charge_to_mass *= charge_scale;
  const float64 dt = 0.05;

  float64 accepted_cons[hybrid::num_conserved_components];
  float64 rhs[hybrid::num_conserved_components];
  hybrid::engine::conservative(accepted_fluid, accepted_field, params, accepted_cons);
  hybrid::engine::fluid_rhs(dt, forcing_field, current, params, rhs);

  const float64 expected_accepted[hybrid::num_conserved_components] = {
      2.0, 0.27999999999999997, 0.16000000000000003, 0.24, 2.7108535242058465};
  for (int c = 0; c < hybrid::num_conserved_components; ++c) {
    REQUIRE(accepted_cons[c] == Catch::Approx(expected_accepted[c]).epsilon(tolerance));
  }

  // All three field stages produce identical working = accepted + rhs
  float64 working[hybrid::num_conserved_components] = {};
  for (int c = 0; c < hybrid::num_conserved_components; ++c) {
    working[c] = accepted_cons[c] + rhs[c];
  }
  const float64 expected_working[hybrid::num_conserved_components] = {
      2.0, 0.27647499999999997, 0.16727500000000003, 0.23857499999999998, 2.7198535242058464};
  for (int c = 0; c < hybrid::num_conserved_components; ++c) {
    REQUIRE(working[c] == Catch::Approx(expected_working[c]).epsilon(tolerance));
  }

  // Average = 50/50 between working and accepted
  float64 averaged[hybrid::num_conserved_components] = {};
  for (int c = 0; c < hybrid::num_conserved_components; ++c) {
    averaged[c] = 0.5 * (working[c] + accepted_cons[c]);
  }
  const float64 expected_averaged[hybrid::num_conserved_components] = {
      2.0, 0.27823749999999997, 0.16363750000000005, 0.2392875, 2.715353524205846};
  for (int c = 0; c < hybrid::num_conserved_components; ++c) {
    REQUIRE(averaged[c] == Catch::Approx(expected_averaged[c]).epsilon(tolerance));
  }
}

TEST_CASE("PCC2 fluid update uses accepted conservation and working-field forcing")
{
  const float64 fluid[hybrid::num_fluid_components]          = {1.0, 0.1, 0.2, 0.3, 0.8,
                                                                0.5, 0.4, 0.3, 0.2, 0.6};
  const float64 accepted_field[hybrid::num_field_components] = {0.1, 0.2, 0.3, 1.0, 0.0, 0.0};
  const float64 working_field[hybrid::num_field_components]  = {2.0, -1.0, 0.5, 0.2, 3.1, -2.1};
  const float64 current[hybrid::num_current_components]      = {0.4, -0.3, 0.2, -0.1};
  const auto    params                                       = fluid_params();
  float64       baseline[hybrid::num_conserved_components];
  float64       forcing[hybrid::num_conserved_components];
  hybrid::engine::conservative(fluid, accepted_field, params, baseline);
  hybrid::engine::fluid_rhs(0.05, working_field, current, params, forcing);

  REQUIRE(baseline[4] == Catch::Approx(0.1425 + 2.1 + 0.5));
  REQUIRE(forcing[1] == Catch::Approx(-0.039725));
  REQUIRE(forcing[2] == Catch::Approx(0.021625));
  REQUIRE(forcing[3] == Catch::Approx(-0.007575));
  REQUIRE(forcing[4] == Catch::Approx(0.0425));
  float64 accepted_forcing[hybrid::num_conserved_components];
  hybrid::engine::fluid_rhs(0.05, accepted_field, current, params, accepted_forcing);
  REQUIRE(!std::equal(forcing, forcing + hybrid::num_conserved_components, accepted_forcing));
}
