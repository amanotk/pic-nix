// -*- C++ -*-
#ifndef _HYBRID_ENGINE_CORNER_HPP_
#define _HYBRID_ENGINE_CORNER_HPP_

#include "engine/fluid_primitives.hpp"
#include "hybrid.hpp"

#include "nix/array_types.hpp"

namespace hybrid::engine
{
///
/// Operators of the grid with the magnetic field at the cell corners and everything else at the
/// cell centers. The corner (iz, iy, ix) is the one above the center (iz, iy, ix) along each
/// active dimension, at (i + 1/2) along x and so on. A dimension without extent (`false`) has no
/// staggering and no derivative.
///
/// A derivative is the difference of two neighbors, averaged over the active transverse
/// dimensions. Such differences along two dimensions commute, so that the divergence of a curl is
/// zero to the round-off error: `div B` at the centers does not change when B is advanced with
/// the curl of E. This holds for a uniform grid.
///
template <bool ActiveZ, bool ActiveY, bool ActiveX>
struct CornerOperator {
  using Array = nix::Array4D<float64>;

  static constexpr int nz = ActiveZ ? 1 : 0;
  static constexpr int ny = ActiveY ? 1 : 0;
  static constexpr int nx = ActiveX ? 1 : 0;

  /// number of cells (corners) around a corner (cell)
  static constexpr int num_neighbors = (1 + nz) * (1 + ny) * (1 + nx);

  /// average at a cell center of the values at its corners
  static float64 corner_to_center(const Array& array, int iz, int iy, int ix, int component)
  {
    return average(array, iz - nz, iy - ny, ix - nx, component);
  }

  /// average at a corner of the values at the cell centers around it
  static float64 center_to_corner(const Array& array, int iz, int iy, int ix, int component)
  {
    return average(array, iz, iy, ix, component);
  }

  /// rot V at a corner from the values at the cell centers around it; the components of V are
  /// first, first + 1 and first + 2
  static void curl_at_corner(const Array& array, int iz, int iy, int ix, int first,
                             const GridSpacing& spacing, float64 curl[num_vector_components])
  {
    curl_of(array, iz, iy, ix, first, spacing, curl);
  }

  /// rot V at a cell center from the values at its corners
  static void curl_at_center(const Array& array, int iz, int iy, int ix, int first,
                             const GridSpacing& spacing, float64 curl[num_vector_components])
  {
    curl_of(array, iz - nz, iy - ny, ix - nx, first, spacing, curl);
  }

  /// div V at a cell center from the values at its corners
  static float64 divergence_at_center(const Array& array, int iz, int iy, int ix, int first,
                                      const GridSpacing& spacing)
  {
    const int jz = iz - nz;
    const int jy = iy - ny;
    const int jx = ix - nx;
    return difference_x(array, jz, jy, jx, first) / spacing.x +
           difference_y(array, jz, jy, jx, first + 1) / spacing.y +
           difference_z(array, jz, jy, jx, first + 2) / spacing.z;
  }

private:
  // The functions below act on the box of points from (iz, iy, ix) to (iz + nz, iy + ny, ix + nx).

  static float64 average(const Array& array, int iz, int iy, int ix, int component)
  {
    float64 sum = 0;
    for (int jz = 0; jz <= nz; ++jz) {
      for (int jy = 0; jy <= ny; ++jy) {
        for (int jx = 0; jx <= nx; ++jx) {
          sum += array(iz + jz, iy + jy, ix + jx, component);
        }
      }
    }
    return sum / num_neighbors;
  }

  static float64 difference_x(const Array& array, int iz, int iy, int ix, int component)
  {
    if constexpr (!ActiveX) {
      return 0;
    } else {
      float64 sum = 0;
      for (int jz = 0; jz <= nz; ++jz) {
        for (int jy = 0; jy <= ny; ++jy) {
          sum +=
              array(iz + jz, iy + jy, ix + 1, component) - array(iz + jz, iy + jy, ix, component);
        }
      }
      return sum / ((1 + nz) * (1 + ny));
    }
  }

  static float64 difference_y(const Array& array, int iz, int iy, int ix, int component)
  {
    if constexpr (!ActiveY) {
      return 0;
    } else {
      float64 sum = 0;
      for (int jz = 0; jz <= nz; ++jz) {
        for (int jx = 0; jx <= nx; ++jx) {
          sum +=
              array(iz + jz, iy + 1, ix + jx, component) - array(iz + jz, iy, ix + jx, component);
        }
      }
      return sum / ((1 + nz) * (1 + nx));
    }
  }

  static float64 difference_z(const Array& array, int iz, int iy, int ix, int component)
  {
    if constexpr (!ActiveZ) {
      return 0;
    } else {
      float64 sum = 0;
      for (int jy = 0; jy <= ny; ++jy) {
        for (int jx = 0; jx <= nx; ++jx) {
          sum +=
              array(iz + 1, iy + jy, ix + jx, component) - array(iz, iy + jy, ix + jx, component);
        }
      }
      return sum / ((1 + ny) * (1 + nx));
    }
  }

  static void curl_of(const Array& array, int iz, int iy, int ix, int first,
                      const GridSpacing& spacing, float64 curl[num_vector_components])
  {
    curl[0] = difference_y(array, iz, iy, ix, first + 2) / spacing.y -
              difference_z(array, iz, iy, ix, first + 1) / spacing.z;
    curl[1] = difference_z(array, iz, iy, ix, first + 0) / spacing.z -
              difference_x(array, iz, iy, ix, first + 2) / spacing.x;
    curl[2] = difference_x(array, iz, iy, ix, first + 1) / spacing.x -
              difference_y(array, iz, iy, ix, first + 0) / spacing.y;
  }
};
} // namespace hybrid::engine

#endif
