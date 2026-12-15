// -*- C++ -*-
#ifndef _HYBRID_OHM_HYBRID_OHM_GS_HPP_
#define _HYBRID_OHM_HYBRID_OHM_GS_HPP_

#include "hybrid_ohm.hpp"

namespace hybrid
{
///
/// The symmetric Gauss-Seidel iteration of the legacy code (the counterpart of PicPoissonBasic):
/// a forward and a backward Gauss-Seidel sweep over each chunk, each followed by the halo exchange
/// of the electric field, until the joint relative residual of the three components falls below the
/// tolerance. The iteration works in place on the chunk arrays, starting from the electric field
/// they hold; when it reaches the iteration limit, the last iterate is kept and the solve still
/// succeeds (the statistics tell whether it converged).
///
class HybridOhmGs : public HybridOhm
{
public:
  using HybridOhm::HybridOhm;

  int update_mapping(elliptic::ChunkAccessor& accessor) override;
  int copy_chunk_to_src(elliptic::ChunkAccessor& accessor) override;
  int copy_sol_to_chunk(elliptic::ChunkAccessor& accessor) override;
  int solve(elliptic::ChunkAccessor& accessor) override;
};
} // namespace hybrid

#endif
