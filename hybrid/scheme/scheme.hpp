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
  std::ostream&         ohm_log; ///< GS history; a disabled stream when not kept
};

///
/// Time integration of a model: the order of the stages, the components it calls and the
/// scratch storage it needs on each chunk.
///
class Scheme
{
public:
  virtual ~Scheme() = default;

  /// name of the scheme (the `scheme` key: "pcc2", "ab3", "rk3")
  virtual const char* name() const = 0;

  /// zero-filled scratch storage of this scheme for a chunk
  virtual std::unique_ptr<Workspace> create_workspace(const HybridChunk& chunk) const = 0;

  /// state derived once after setup (e.g. the initial kinetic moments); a restart keeps the
  /// loaded state
  virtual void initialize(StepContext& context, bool restart) = 0;

  /// advance the accepted state of every chunk by one time step
  virtual void step(StepContext& context) = 0;

  /// electromagnetic field at the cell centers that accelerates the particles, from the accepted
  /// state: field_cell, with the electric field E - eta J if there is a resistivity (the resistive
  /// part does not accelerate the particles). It is set in the interior and in `layer` layers of
  /// ghost cells, fewer than the boundary margin. The default takes J from field_cell, and a
  /// scheme with another J in its particle push must override it.
  virtual nix::Array4D<float64> get_particle_field(HybridChunk& chunk, const PushParameters& param,
                                                   int layer) const;
};

/// parameters of a time step of the model on the grid of chunk (every chunk has the same spacing)
PushParameters make_push_parameters(const Model& model, HybridChunk& chunk, float64 delt,
                                    float64 cfl_limit);

/// the scheme of a model (Model::scheme, or the default of the model: RK3 for qntf, AB3 for
/// hybrid)
std::unique_ptr<Scheme> make_scheme(const Model& model);
} // namespace hybrid

#endif
