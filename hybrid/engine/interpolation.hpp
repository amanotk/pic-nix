// -*- C++ -*-
#ifndef _HYBRID_ENGINE_INTERPOLATION_HPP_
#define _HYBRID_ENGINE_INTERPOLATION_HPP_

#include "hybrid.hpp"
#include "nix/array_types.hpp"
#include "nix/primitives.hpp"
#include "nix/xtensor/xtensor_particle.hpp"

namespace hybrid::engine
{
///
/// Second-order (MC2) shape function of a particle on the cell-centered grid. Along each
/// dimension the stencil is the nearest cell and its two neighbors, starting at index i0 with the
/// weights w; a dimension without extent has the single cell Lb with weight one.
///
struct ParticleShape {
  int     iz0, iy0, ix0; ///< first cell of the stencil
  int     sz, sy, sx;    ///< stencil size (3, or 1 without extent)
  float64 wz[3], wy[3], wx[3];
};

/// stencil and weights along one dimension of the grid starting at xmin with spacing delta
inline void shape_weights(bool has_dim, float64 x, float64 xmin, float64 delta, int lb, int& i0,
                          int& size, float64 w[3])
{
  if (!has_dim) {
    i0   = lb;
    size = 1;
    w[0] = 1;
    w[1] = 0;
    w[2] = 0;
    return;
  }
  const float64 rdx = 1 / delta;
  const int     i   = nix::primitives::digitize(x, xmin, rdx);
  nix::primitives::shape_mc<2>(x, xmin + (i + 0.5) * delta, rdx, w);
  i0   = lb + i - 1;
  size = 3;
}

/// shape function of a particle at position (x, y, z) in the chunk of particle
inline ParticleShape particle_shape(const nix::XtensorParticle& particle, const float64 position[3])
{
  ParticleShape shape;
  shape_weights(particle.has_xdim, position[0], particle.xmin, particle.delx, particle.Lbx,
                shape.ix0, shape.sx, shape.wx);
  shape_weights(particle.has_ydim, position[1], particle.ymin, particle.dely, particle.Lby,
                shape.iy0, shape.sy, shape.wy);
  shape_weights(particle.has_zdim, position[2], particle.zmin, particle.delz, particle.Lbz,
                shape.iz0, shape.sz, shape.wz);
  return shape;
}

/// cell-centered field interpolated with the particle shape
inline void interpolate_field(const nix::Array4D<float64>& field, const ParticleShape& shape,
                              float64 result[num_field_components])
{
  for (int component = 0; component < num_field_components; ++component) {
    result[component] = 0;
  }
  for (int jz = 0; jz < shape.sz; ++jz) {
    for (int jy = 0; jy < shape.sy; ++jy) {
      for (int jx = 0; jx < shape.sx; ++jx) {
        const float64  weight = shape.wx[jx] * shape.wy[jy] * shape.wz[jz];
        const float64* value  = &field(shape.iz0 + jz, shape.iy0 + jy, shape.ix0 + jx, 0);
        for (int component = 0; component < num_field_components; ++component) {
          result[component] += weight * value[component];
        }
      }
    }
  }
}
} // namespace hybrid::engine

#endif
