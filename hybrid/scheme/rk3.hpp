// -*- C++ -*-
#ifndef _HYBRID_SCHEME_RK3_HPP_
#define _HYBRID_SCHEME_RK3_HPP_

#include "scheme.hpp"

namespace hybrid
{
///
/// Third-order TVD Runge-Kutta scheme for the quasi-neutral two-fluid model: each of the three
/// stages solves Ohm's law (no filter) and then advances the field and the fluid.
///
class QntfRk3Scheme final : public Scheme
{
public:
  const char* name() const override;

  std::unique_ptr<Workspace> create_workspace(const HybridChunk& chunk) const override;

  void initialize(StepContext& context, bool restart) override;

  void step(StepContext& context) override;
};
} // namespace hybrid

#endif
