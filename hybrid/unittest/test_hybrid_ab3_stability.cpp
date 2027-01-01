// -*- C++ -*-
#include "engine/ab3_stability.hpp"

#include <catch2/catch_all.hpp>

#include <complex>

using hybrid::engine::Ab3Stability;

namespace
{
using complex = std::complex<float64>;

/// unit density and magnetic field, with lengths in d_i and times in 1 / Omega_i
Ab3Stability::Plasma unit_plasma(float64 mass_ratio)
{
  Ab3Stability::Plasma plasma;
  plasma.electron_gyrofrequency      = mass_ratio;
  plasma.ion_gyrofrequency           = 1;
  plasma.inertial_wavenumber_squared = 1 + mass_ratio;
  plasma.fast_speed_squared          = 0;
  plasma.advection_rate              = 0;
  plasma.diffusivity                 = 0;
  return plasma;
}

/// amplitude of y' = lambda y after a number of steps of the third-order Adams-Bashforth scheme
float64 integrate(complex lambda, float64 delt, int steps)
{
  complex y  = 1;
  complex f1 = lambda * std::exp(-lambda * delt);
  complex f2 = lambda * std::exp(-2.0 * lambda * delt);
  for (int n = 0; n < steps; ++n) {
    const complex f0 = lambda * y;
    y += delt * (23.0 * f0 - 16.0 * f1 + 5.0 * f2) / 12.0;
    f2 = f1;
    f1 = f0;
  }
  return std::abs(y);
}

/// the scheme is stable just below the given time step and unstable just above
void require_limit(complex lambda, float64 delt)
{
  REQUIRE(integrate(lambda, 0.99 * delt, 5000) < 10);
  REQUIRE(integrate(lambda, 1.02 * delt, 5000) > 1.0e3);
}
} // namespace

TEST_CASE("ab3 time step limit of the whistler at the grid scale")
{
  const float64 h         = 0.25;
  const float64 k2        = 4 / (h * h);
  const auto    plasma    = unit_plasma(100);
  const float64 frequency = 100 * k2 / (k2 + 101);

  require_limit({0, frequency}, 1 / Ab3Stability(h, 0).wave_rate(plasma));

  // a pass of the filter moves the fastest wave to a longer wavelength
  float64 filtered = 0;
  for (int i = 1; i < 1000; ++i) {
    const float64 s = i / 1000.0;
    filtered        = std::max(filtered, (1 - s) * 100 * s * k2 / (s * k2 + 101));
  }
  REQUIRE(Ab3Stability(h, 1).wave_rate(plasma) * Ab3Stability::oscillation_limit ==
          Catch::Approx(filtered).epsilon(0.01));
  REQUIRE(Ab3Stability(h, 2).wave_rate(plasma) < Ab3Stability(h, 1).wave_rate(plasma));
}

TEST_CASE("ab3 time step limit of the resistive decay")
{
  const float64 h      = 0.1;
  const float64 k2     = 4 / (h * h);
  auto          plasma = unit_plasma(25);

  plasma.electron_gyrofrequency = 0;
  plasma.diffusivity            = 0.3;
  require_limit({-0.3 * k2 * 26 / (k2 + 26), 0}, 1 / Ab3Stability(h, 0).wave_rate(plasma));
}

TEST_CASE("ab3 time step limit of the electron advection")
{
  // the first-order upwind difference at the shortest wavelength, lambda = -2 u / h
  auto plasma = unit_plasma(1);

  plasma.advection_rate = 1000;
  require_limit({-2000, 0}, 1 / Ab3Stability::entropy_rate(plasma));
}

TEST_CASE("ab3 time step limit of a coarse grid is that of the ion gyration")
{
  REQUIRE(Ab3Stability(100.0, 1).wave_rate(unit_plasma(100)) == Catch::Approx(1.0));
}

TEST_CASE("ab3 has no stable time step without a finite plasma")
{
  auto plasma = unit_plasma(100);

  SECTION("a cell without particles is limited by the electron gyration")
  {
    plasma.inertial_wavenumber_squared = 0;
    REQUIRE(Ab3Stability(0.25, 0).wave_rate(plasma) ==
            Catch::Approx(100 / Ab3Stability::oscillation_limit));
  }
  SECTION("not a number")
  {
    plasma.advection_rate = std::numeric_limits<float64>::quiet_NaN();
    REQUIRE(std::isinf(Ab3Stability(0.25, 0).wave_rate(plasma)));
    plasma                    = unit_plasma(100);
    plasma.fast_speed_squared = std::numeric_limits<float64>::quiet_NaN();
    REQUIRE(std::isinf(Ab3Stability(0.25, 0).wave_rate(plasma)));
  }
}
