// -*- C++ -*-
#ifndef _HYBRID_SCHEME_PCC2_HPP_
#define _HYBRID_SCHEME_PCC2_HPP_

#include "scheme.hpp"

namespace hybrid
{
///
/// Second-order predictor-corrector-corrector scheme for kinetic ions and fluid electrons
/// (Kunz et al., J. Comput. Phys., 2014): three field and fluid advances, each followed by Ohm's
/// law with two filter passes; the particles are pushed in the correctors.
///
class HybridPcc2Scheme final : public Scheme
{
public:
  const char* name() const override;

  std::unique_ptr<Workspace> create_workspace(const HybridChunk& chunk) const override;

  void initialize(StepContext& context, bool restart) override;

  void step(StepContext& context) override;
};
} // namespace hybrid

#endif
