// -*- C++ -*-
#ifndef _HYBRID_SCHEME_SCHEME_HPP_
#define _HYBRID_SCHEME_SCHEME_HPP_

#include "services.hpp"

#include "hybrid_model.hpp"
#include "hybrid_workspace.hpp"

#include <memory>
#include <ostream>

namespace hybrid
{
///
/// What a scheme needs for one step (or its initialization). It is built for each step and holds
/// no reference to a chunk, so it stays valid across load balancing.
///
struct StepContext {
  SchemeServices&       services;
  const Model&          model;
  const PushParameters& param;
  int                   step;    ///< the step being taken (curstep)
  std::ostream&         ohm_log; ///< SSOR2 history; a disabled stream when not kept
};

///
/// Time integration of a model: the order of the stages, the components it calls and the
/// scratch storage it needs on each chunk.
///
class Scheme
{
public:
  virtual ~Scheme() = default;

  /// name of the scheme (the `scheme` key: "pcc2", "rk3")
  virtual const char* name() const = 0;

  /// zero-filled scratch storage of this scheme for a chunk
  virtual std::unique_ptr<Workspace> create_workspace(const HybridChunk& chunk) const = 0;

  /// state derived once after setup (e.g. the initial kinetic moments); a restart keeps the
  /// loaded state
  virtual void initialize(StepContext& context, bool restart) = 0;

  /// advance the accepted state of every chunk by one time step
  virtual void step(StepContext& context) = 0;
};

/// parameters of a time step of the model on the grid of chunk (every chunk has the same spacing)
PushParameters make_push_parameters(const Model& model, HybridChunk& chunk, float64 delt,
                                    float64 electron_entropy, const engine::Ssor2Config& ssor2,
                                    float64 cfl_limit);

/// the scheme of a model (Model::scheme, or the default of the model: RK3 for qntf, PCC2 for
/// hybrid)
std::unique_ptr<Scheme> make_scheme(const Model& model);
} // namespace hybrid

#endif
