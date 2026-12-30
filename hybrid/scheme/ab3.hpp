// -*- C++ -*-
#ifndef _HYBRID_SCHEME_AB3_HPP_
#define _HYBRID_SCHEME_AB3_HPP_

#include "scheme.hpp"

namespace hybrid
{
///
/// Scheme of the standard hybrid model (kinetic ions, no ion fluid) with one particle push and one
/// solution of Ohm's law per step.
///
/// The magnetic field is at the cell corners and everything else at the cell centers (see
/// engine/corner.hpp), with finite differences and no numerical dissipation. A step from n to
/// n + 1 is
///
/// 1. E and the rate of change of the electron entropy at n + 1/2, extrapolated from the steps n,
///    n - 1 and n - 2 (third-order Adams-Bashforth; the first two steps use the first and second
///    orders),
/// 2. B at n + 1 from Faraday's law with this E,
/// 3. the particle push with this E and the mean of B at n and n + 1, and the new ion moments,
/// 4. the electron fluid at n + 1 from quasi-neutrality, Ampere's law and the entropy,
/// 5. E at n + 1 from Ohm's law.
///
class HybridAb3Scheme final : public Scheme
{
public:
  const char* name() const override;

  std::unique_ptr<Workspace> create_workspace(const HybridChunk& chunk) const override;

  /// std::invalid_argument with an ion fluid or a non-periodic domain; computes the magnetic field
  /// at the cell centers, the electron fluid and the electric field of the initial state
  void initialize(StepContext& context, bool restart) override;

  void step(StepContext& context) override;
};
} // namespace hybrid

#endif
