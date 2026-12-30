// -*- C++ -*-
#ifndef _HYBRID_SCHEME_SERVICES_HPP_
#define _HYBRID_SCHEME_SERVICES_HPP_

#include "hybrid.hpp"
#include "hybrid_chunk.hpp"
#include "hybrid_profile.hpp"

#include "engine/fluid_primitives.hpp"
#include "engine/mc2.hpp"
#include "engine/phasespeed.hpp"

#include "elliptic/elliptic.hpp"

#include "nix/chunk.hpp"

#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

namespace hybrid
{
/// parameters of a time step, shared by all chunks
struct PushParameters {
  float64                 delt;
  engine::FluidParameters fluid;
  engine::GridSpacing     spacing;
  float64                 cfl_limit; ///< largest Courant number of the phase speeds
  float64                 eta;       ///< resistivity of Ohm's law, E = eta J (0: none)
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

  /// global sums of count values, in place
  virtual void allreduce_sum(float64* values, int count) = 0;

  /// global sum
  virtual int64 allreduce_sum(int64 value) = 0;

  /// global maxima of count values, in place
  virtual void allreduce_max(float64* values, int count) = 0;

  /// solver of Ohm's law (a HybridOhm behind elliptic::Solver)
  virtual elliptic::Solver& ohm_solver() = 0;

  /// wall-clock time of the stages
  virtual StageProfile& profile() = 0;

  /// called after each field and fluid advance with the name of the stage
  virtual void stage_completed(const char* name) = 0;
};
} // namespace hybrid

#endif
