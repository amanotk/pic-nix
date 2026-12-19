// -*- C++ -*-
#ifndef _TEST_HYBRID_UNITS_HPP_
#define _TEST_HYBRID_UNITS_HPP_

#include "nix/nix.hpp"

#include <cmath>
#include <cstddef>

///
/// Several unit tests check values computed in the Gaussian units of the legacy code. They convert
/// their Gaussian input to the rationalized Lorentz-Heaviside units of the code: electric and
/// magnetic fields scale with 1 / sqrt(4 pi), and charges (charge-to-mass ratios, charge and
/// current densities) with sqrt(4 pi). Mass densities, velocities, pressures, energies and their
/// fluxes are the same in both systems, so the expected values of those stay valid.
///
namespace hybrid_test
{
inline const double sqrt_four_pi = std::sqrt(nix::math::pi4);
inline const double field_scale  = 1 / sqrt_four_pi; ///< Gaussian field to Lorentz-Heaviside
inline const double charge_scale = sqrt_four_pi;     ///< Gaussian charge to Lorentz-Heaviside

/// array that converts to a pointer, so that it can be passed to the engine functions
template <std::size_t N>
struct Array {
  double value[N];

  operator const double*() const
  {
    return value;
  }
};

/// array scaled by factor (field_scale or charge_scale)
template <std::size_t N>
Array<N> scaled(const double (&array)[N], double factor)
{
  Array<N> result;
  for (std::size_t i = 0; i < N; ++i) {
    result.value[i] = array[i] * factor;
  }
  return result;
}
} // namespace hybrid_test

#endif
