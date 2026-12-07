// -*- C++ -*-
#ifndef _HYBRID_ENGINE_RK3_HPP_
#define _HYBRID_ENGINE_RK3_HPP_

#include "nix/nix.hpp"

#include <array>

namespace hybrid::engine
{
///
/// Coefficients of one stage of the TVD third-order Runge-Kutta scheme.
///
/// A stage advances a state as
///
///   u = initial * u(n) + current * u + increment * L(u)
///
/// where u(n) is the state at the beginning of the step and L(u) the time step times the
/// right-hand side evaluated with the current state u.
///
struct Rk3Coefficients {
  nix::float64 initial;
  nix::float64 current;
  nix::float64 increment;
};

/// stages of the TVD third-order Runge-Kutta scheme (Shu and Osher, J. Comput. Phys., 1988)
inline constexpr std::array<Rk3Coefficients, 3> tvd_rk3_stages = {{
    {1.0, 0.0, 1.0},
    {3.0 / 4.0, 1.0 / 4.0, 1.0 / 4.0},
    {1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0},
}};
} // namespace hybrid::engine

#endif
