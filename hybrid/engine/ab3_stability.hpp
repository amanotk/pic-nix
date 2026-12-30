// -*- C++ -*-
#ifndef _HYBRID_ENGINE_AB3_STABILITY_HPP_
#define _HYBRID_ENGINE_AB3_STABILITY_HPP_

#include "engine/fluid_primitives.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace hybrid::engine
{
///
/// Largest stable time step of the ab3 scheme in a uniform plasma, from the linear waves of its
/// finite differences.
///
/// The third-order Adams-Bashforth scheme is stable for an oscillation up to omega dt = 0.72 and
/// for a decay up to gamma dt = 6/11. With s = sin^2(k h / 2), a wave along an axis has the
/// effective wavenumber K^2 = 4 s / h^2, and each pass of the filter multiplies the electric field
/// by 1 - s. The largest rate over s bounds that of the oblique waves as well. It includes
///
/// - the whistler, Omega_e K^2 d_e^2 / (1 + K^2 d_e^2) for the propagation along the magnetic
///   field, and the fast magnetosonic wave, which matters on a coarse grid,
/// - the advection by the electrons,
/// - the resistive decay, eta K^2 / (1 + K^2 d_e^2) with the magnetic diffusivity eta.
///
/// The gyration of the ions is limited to Omega_i dt = 1.
///
/// The upwind advection of the electron entropy has no filter and is limited on its own, to
/// sum_d |u_d| dt / h_d = 3/11. Only the variation of the entropy grows beyond it, where the
/// electrons are that fast.
///
class Ab3Stability
{
public:
  static constexpr float64 oscillation_limit = 0.7236;
  static constexpr float64 decay_limit       = 6.0 / 11;
  static constexpr float64 advection_limit   = 3.0 / 11;
  static constexpr float64 gyration_limit    = 1.0;

  /// plasma of a cell
  struct Plasma {
    float64 electron_gyrofrequency;
    float64 ion_gyrofrequency;
    float64 inertial_wavenumber_squared; ///< 1 / d_e^2, of the electrons and ions together
    float64 fast_speed_squared;          ///< v_A^2 + c_s^2
    float64 advection_rate;              ///< sum_d |u_d| / h_d of the electrons
    float64 diffusivity;                 ///< eta c^2
  };

  /// min_spacing is the smallest spacing of the dimensions with extent
  Ab3Stability(float64 min_spacing, int electric_filter)
  {
    for (int i = 0; i < num_samples; ++i) {
      const float64 s       = static_cast<float64>(i + 1) / num_samples;
      wavenumber_squared[i] = 4 * s / (min_spacing * min_spacing);
      filter[i]             = std::pow(1 - s, electric_filter);
      derivative[i]         = 2 * std::sqrt(s * (1 - s));
    }
  }

  /// reciprocal of the largest stable time step of the advection of the electron entropy
  static float64 entropy_rate(const Plasma& p)
  {
    return p.advection_rate / advection_limit;
  }

  /// reciprocal of the largest stable time step of the waves; infinite if it is not a finite number
  float64 wave_rate(const Plasma& p) const
  {
    float64 result = p.ion_gyrofrequency / gyration_limit;
    for (int i = 0; i < num_samples; ++i) {
      const float64 k2        = wavenumber_squared[i];
      const float64 inertia   = 1 / (k2 + p.inertial_wavenumber_squared);
      const float64 reduction = p.inertial_wavenumber_squared * inertia;
      const float64 whistler  = p.electron_gyrofrequency * k2 * inertia;
      const float64 wave = std::sqrt(whistler * whistler + k2 * p.fast_speed_squared * reduction);
      const float64 oscillation = wave + derivative[i] * p.advection_rate;
      const float64 decay       = p.diffusivity * k2 * reduction;
      const float64 rate = filter[i] * (oscillation / oscillation_limit + decay / decay_limit);
      if (!(rate <= result)) {
        result = rate; // or not a number, which std::max would drop
      }
      if (std::isnan(result)) {
        break;
      }
    }
    return std::isfinite(result) ? result : std::numeric_limits<float64>::infinity();
  }

private:
  static constexpr int num_samples = 16;

  std::array<float64, num_samples> wavenumber_squared;
  std::array<float64, num_samples> filter;
  std::array<float64, num_samples> derivative; ///< of the central difference, times h
};
} // namespace hybrid::engine

#endif
