// -*- C++ -*-
#ifndef _HYBRID_WORKSPACE_HPP_
#define _HYBRID_WORKSPACE_HPP_

namespace hybrid
{
///
/// Scratch storage of the time integration of one chunk.
///
/// A workspace is not part of the accepted state: it is not serialized and does not migrate with
/// its chunk. The application attaches one to every chunk after setup, restart and rebalance
/// (HybridChunk::set_workspace()). The scheme decides its type (scheme/workspace.hpp).
///
class Workspace
{
public:
  virtual ~Workspace() = default;
};
} // namespace hybrid

#endif
