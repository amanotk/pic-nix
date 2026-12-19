// -*- C++ -*-
#ifndef _TEST_HYBRID_DATA_HPP_
#define _TEST_HYBRID_DATA_HPP_

#include "hybrid_chunk.hpp"
#include "scheme/workspace.hpp"

namespace hybrid_test
{
///
/// Accepted state and stage workspace of a chunk in one view, as the tests read them.
///
struct ChunkData : hybrid::HybridChunk::StateView {
  nix::Array5D<float64>&     phase_cell;
  nix::Array4D<float64>&     curl_b;
  nix::Array4D<float64>&     work_fluid;
  nix::Array4D<float64>&     work_field_cell;
  nix::Array4D<float64>&     work_field_staggered;
  nix::Array3D<float64>&     filter_scratch;
  hybrid::engine::Mc2Solver& mc2;
  hybrid::engine::OhmSystem& ohm;
};

/// the view of a chunk with a stage workspace
inline ChunkData chunk_data(hybrid::HybridChunk& chunk)
{
  auto& w = chunk.workspace<hybrid::StageWorkspace>();
  return {chunk.state(),          w.phase_cell,     w.curl_b, w.work_fluid, w.work_field_cell,
          w.work_field_staggered, w.filter_scratch, w.mc2,    w.ohm};
}
} // namespace hybrid_test

#endif
