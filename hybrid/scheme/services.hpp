// -*- C++ -*-
#ifndef _HYBRID_SCHEME_SERVICES_HPP_
#define _HYBRID_SCHEME_SERVICES_HPP_

#include "hybrid.hpp"
#include "hybrid_chunk.hpp"
#include "hybrid_profile.hpp"

#include "engine/fluid_primitives.hpp"
#include "engine/mc2.hpp"
#include "engine/ohm_solver.hpp"
#include "engine/phasespeed.hpp"
#include "engine/ssor2.hpp"

#include "nix/chunk.hpp"

#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

namespace hybrid
{
/// parameters of a time step, shared by all chunks
struct PushParameters {
  float64                       delt;
  engine::PhaseSpeedParameters  phase;
  engine::FluidParameters       fluid;
  engine::GridSpacing           grid_spacing;
  engine::FluxSpacing           flux_spacing;
  engine::OhmSolverCoefficients ssor2_coefficients;
  engine::Ssor2Config           ssor2_config;
  float64                       cfl_limit; ///< largest Courant number of the phase speeds
};

///
/// Non-owning view of the chunks of a rank as HybridChunk&, in their order.
///
class ChunkRange
{
public:
  using base_iterator = std::vector<std::unique_ptr<nix::Chunk>>::iterator;

  class iterator
  {
  public:
    explicit iterator(base_iterator it) : it(it)
    {
    }

    HybridChunk& operator*() const
    {
      return static_cast<HybridChunk&>(**it);
    }

    iterator& operator++()
    {
      ++it;
      return *this;
    }

    bool operator!=(const iterator& other) const
    {
      return it != other.it;
    }

  private:
    base_iterator it;
  };

  ChunkRange(base_iterator first, base_iterator last) : first(first), last(last)
  {
  }

  iterator begin() const
  {
    return iterator(first);
  }

  iterator end() const
  {
    return iterator(last);
  }

  size_t size() const
  {
    return static_cast<size_t>(last - first);
  }

  HybridChunk& front() const
  {
    return static_cast<HybridChunk&>(**first);
  }

private:
  base_iterator first;
  base_iterator last;
};

///
/// What the components of a time step need from the application: the chunks, halo exchange,
/// particle migration and global reductions. Virtual calls happen once per stage or exchange,
/// never per cell or particle.
///
class SchemeServices
{
public:
  virtual ~SchemeServices() = default;

  /// the chunks of this rank
  virtual ChunkRange chunks() = 0;

  /// one chunk on one rank (the legacy periodic moment path)
  virtual bool single_chunk() const = 0;

  /// rank 0, for warnings and logs
  virtual bool is_root() const = 0;

  /// exchange the halos of the given requests on all chunks (their modes must differ)
  virtual void exchange_halo(std::initializer_list<HaloRequest> requests) = 0;

  /// move the particles that left their chunk to the neighbors
  virtual void migrate_particles() = 0;

  /// global sums of two values
  virtual std::pair<float64, float64> allreduce_sum(float64 first, float64 second) = 0;

  /// global sum
  virtual int64 allreduce_sum(int64 value) = 0;

  /// global maximum
  virtual float64 allreduce_max(float64 value) = 0;

  /// wall-clock time of the stages
  virtual StageProfile& profile() = 0;

  /// called after each field and fluid advance with the name of the stage
  virtual void stage_completed(const char* name) = 0;
};
} // namespace hybrid

#endif
