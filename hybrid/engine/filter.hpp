// -*- C++ -*-
#ifndef _HYBRID_ENGINE_FILTER_HPP_
#define _HYBRID_ENGINE_FILTER_HPP_

#include "hybrid.hpp"

#include "nix/array_types.hpp"
#include "nix/filter.hpp"

#include <array>

namespace hybrid::engine
{
///
/// One pass of the 1-2-1 binomial filter on the kinetic moments. The filter acts only along
/// the active dimensions (the chunk's has_zdim(), has_ydim(), has_xdim()).
///
inline void filter_moments_once(nix::Array5D<float64>& moment, nix::Array3D<float64>& scratch,
                                const CellRange& range, bool active_z, bool active_y, bool active_x)
{
  const std::array<bool, 3> active = {active_z, active_y, active_x};
  const std::array<int, 3>  lb     = {range.Lbz, range.Lby, range.Lbx};
  const std::array<int, 3>  ub     = {range.Ubz, range.Uby, range.Ubx};

  const int num_species = static_cast<int>(moment.shape()[3]);
  for (int species = 0; species < num_species; ++species) {
    for (int component = 0; component < num_moment_components; ++component) {
      // z varies fastest in the sum, as in the legacy code
      nix::filter::binomial_pass<nix::filter::Innermost::Z>(
          active, scratch, lb, ub, [&](int iz, int iy, int ix) -> float64& {
            return moment(iz, iy, ix, species, component);
          });
    }
  }
}

///
/// One pass of the 1-2-1 binomial filter on the electric field of the work state, along the
/// active dimensions only.
///
inline void filter_electric_once(nix::Array4D<float64>& field, nix::Array3D<float64>& scratch,
                                 const CellRange& range, bool active_z, bool active_y,
                                 bool active_x)
{
  const std::array<bool, 3> active = {active_z, active_y, active_x};
  const std::array<int, 3>  lb     = {range.Lbz, range.Lby, range.Lbx};
  const std::array<int, 3>  ub     = {range.Ubz, range.Uby, range.Ubx};

  for (int component = field_component::electric_x; component <= field_component::electric_z;
       ++component) {
    nix::filter::binomial_pass(active, scratch, lb, ub, [&](int iz, int iy, int ix) -> float64& {
      return field(iz, iy, ix, component);
    });
  }
}
} // namespace hybrid::engine

#endif
