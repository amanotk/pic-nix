// -*- C++ -*-
#ifndef _HYBRID_ENGINE_PARTICLE_FIELD_HPP_
#define _HYBRID_ENGINE_PARTICLE_FIELD_HPP_

#include "engine/interpolation.hpp"
#include "hybrid_chunk.hpp"

#include <vector>

namespace hybrid::engine
{
/// number of ghost cells that the shape function of a particle in the chunk reaches
inline int get_shape_reach(int order)
{
  return (order + 1) / 2;
}

///
/// Values eb [index.size(), 6] of a cell-centered electromagnetic field at the particles index of a
/// species, interpolated with the shape function of the run as in the particle push. The field must
/// be set in get_shape_reach() layers of ghost cells.
///
inline void gather_particle_field(const HybridChunk& chunk, const nix::XtensorParticle& particle,
                                  const nix::Array4D<float64>& field, const std::vector<int>& index,
                                  float64* eb)
{
  dispatch_shape(chunk.get_order(), chunk.has_zdim(), chunk.has_ydim(), chunk.has_xdim(),
                 [&](auto order, auto has_z, auto has_y, auto has_x) {
                   using Shape = ParticleShape<order, has_z, has_y, has_x>;
                   for (size_t i = 0; i < index.size(); ++i) {
                     const Shape shape(particle, &particle.xu(index[i], 0));
                     interpolate_field(field, shape, eb + num_field_components * i);
                   }
                 });
}
} // namespace hybrid::engine

#endif
