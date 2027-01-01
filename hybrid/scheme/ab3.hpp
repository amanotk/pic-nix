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
/// 5. E at n + 1 from Ohm's law, starting the solver from the extrapolation of the last three
///    solutions.
///
/// The run stops at a step at which the waves are not stable with the time step (see
/// engine/ab3_stability.hpp).
///
/// A chunk with a non-periodic boundary prescribes in set_boundary_halo() the electric field E_b
/// on it, which lies on cell corners (see the shock example):
///
/// - "faraday_electric", only for the curl of E: the tangential E beyond the boundary is
///   2 E_b - E of the cell mirrored about it, so that their mean on the boundary is E_b, and the
///   normal E is mirrored,
/// - "work_field_cell" and "field_cell": the same at an inflow. At a wall the normal E is reversed
///   instead, as for the particles.
/// - "field_staggered": the corners beyond the boundary only. Those on it follow from Faraday's
///   law, which keeps div B zero in the cells inside.
/// - "ohm_moment" at an inflow: the mean stress on the boundary is that of the incoming plasma. A
///   copy from inside is unstable.
///
class HybridAb3Scheme final : public Scheme
{
public:
  const char* name() const override;

  std::unique_ptr<Workspace> create_workspace(const HybridChunk& chunk) const override;

  /// std::invalid_argument with an ion fluid; computes the magnetic field at the cell centers, the
  /// electron fluid and the electric field of the initial state
  void initialize(StepContext& context, bool restart) override;

  void step(StepContext& context) override;

  /// with J from the magnetic field at the cell corners, as in the particle push
  nix::Array4D<float64> get_particle_field(HybridChunk& chunk, const PushParameters& param,
                                           int layer) const override;

private:
  bool entropy_warned_ = false; ///< the warning of the time step for the entropy is given once
};
} // namespace hybrid

#endif
