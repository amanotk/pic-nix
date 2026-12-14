// -*- C++ -*-
#include "engine/phasespeed.hpp"
#include "test_hybrid_units.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

namespace
{
constexpr double tolerance = 1.0e-13;

// Gaussian test values, converted with test_hybrid_units.hpp
using hybrid_test::charge_scale;
using hybrid_test::field_scale;
using hybrid_test::scaled;

hybrid::engine::FluidParameters parameters()
{
  return {20.0, 5.0 / 3.0, -2.0 * charge_scale, 1.0 * charge_scale, 0.0};
}

const hybrid::engine::GridSpacing spacing = {0.5, 2.0, 4.0};

const float64 gaussian_field[hybrid::num_field_components] = {0.2, -0.3, 0.1, 1.3, -0.8, 0.7};
} // namespace

TEST_CASE("phase cubic solver preserves legacy Halley derivative")
{
  const auto root = hybrid::engine::solve_phase_cubic(3.0, 0.4, 0.8, 0.25, 0.0);
  REQUIRE(root == Catch::Approx(1.342580584291956).epsilon(tolerance));
}

TEST_CASE("default phase speed matches legacy two-fluid formula")
{
  const auto    params                              = parameters();
  const float64 fluid[hybrid::num_fluid_components] = {1.2, 0.3,  -0.2, 0.4,  0.9485643171120767,
                                                       0.8, -0.1, 0.5,  -0.3, 0.6};
  const auto    field                               = scaled(gaussian_field, field_scale);

  float64 phase[hybrid::num_phase_directions * hybrid::num_phase_branches];
  hybrid::engine::default_phase_speed(fluid, field, params, spacing, phase);
  const float64 expected[hybrid::num_phase_directions * hybrid::num_phase_branches] = {
      1.4360640497253883, 1.4360640497253883, 1.1360640497253882,
      1.638197748183572,  1.638197748183572,  1.138197748183572,
      1.5440791010176116, 1.5440791010176116, 1.1440791010176117};
  for (int component = 0; component < hybrid::num_phase_directions * hybrid::num_phase_branches;
       ++component) {
    REQUIRE(phase[component] == Catch::Approx(expected[component]).epsilon(tolerance));
  }
}

TEST_CASE("default phase speed includes kinetic moment contributions")
{
  const auto    params                              = parameters();
  const float64 fluid[hybrid::num_fluid_components] = {1.2, 0.3,  -0.2, 0.4,  0.9485643171120767,
                                                       0.8, -0.1, 0.5,  -0.3, 0.6};
  const auto    field                               = scaled(gaussian_field, field_scale);
  const float64 moment[2 * hybrid::num_moment_components] = {
      0.15, 0.02,  -0.03, 0.04,  0.12, 0.10, 0.08, 0, 0, 0,  // species 0
      0.25, -0.04, 0.05,  -0.02, 0.2,  0.16, 0.18, 0, 0, 0}; // species 1
  const float64 charge_to_mass[2] = {-0.5 * charge_scale, 0.75 * charge_scale};

  float64 phase[hybrid::num_phase_directions * hybrid::num_phase_branches];
  hybrid::engine::default_phase_speed(fluid, field, 2, moment, charge_to_mass, params, spacing,
                                      phase);
  const float64 expected[hybrid::num_phase_directions * hybrid::num_phase_branches] = {
      1.4256419559206712, 1.235904045252528,  1.126933945584754,
      1.583886411603795,  1.3287369099426654, 1.1287369099426654,
      1.5326549065840962, 1.4007981328668573, 1.1336884983153623};
  for (int component = 0; component < hybrid::num_phase_directions * hybrid::num_phase_branches;
       ++component) {
    REQUIRE(phase[component] == Catch::Approx(expected[component]).epsilon(tolerance));
  }
}
