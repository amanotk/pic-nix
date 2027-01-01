// -*- C++ -*-
#ifndef _HYBRID_ENGINE_OHM_BRIDGE_HPP_
#define _HYBRID_ENGINE_OHM_BRIDGE_HPP_

#include "engine/fluid_primitives.hpp"
#include "engine/ohm_source.hpp"
#include "nix/array_types.hpp"

#include <array>

namespace hybrid::engine
{
///
/// Ohm's law system of one chunk for a solver: the electric field (components 0..2 of
/// electric_field, with ghost cells) and the source term (charge moment, then the right-hand side
/// of each component), with the interior bounds and the global index (z, y, x) of the first
/// interior cell
///
struct OhmSystemView {
  nix::Array4D<float64>& electric_field;
  nix::Array4D<float64>& source;
  int                    Lbx;
  int                    Ubx;
  int                    Lby;
  int                    Uby;
  int                    Lbz;
  int                    Ubz;
  std::array<int, 3>     offset;
};

/// Ohm moments moment[num_moment_components] of the two fluids of fluid[num_fluid_components]
inline void fluid_to_moment(const float64 fluid[num_fluid_components], float64 ion_charge_to_mass,
                            float64 electron_charge_to_mass, float64 moment[num_moment_components])
{
  const float64* e                     = &fluid[0];
  const float64* i                     = &fluid[5];
  const float64  ion_linear            = ion_charge_to_mass;
  const float64  electron_linear       = electron_charge_to_mass;
  const float64  ion_squared           = ion_linear * ion_charge_to_mass;
  const float64  electron_squared      = electron_linear * electron_charge_to_mass;
  moment[moment_component::density]    = electron_squared * e[0] + ion_squared * i[0];
  moment[moment_component::momentum_x] = electron_squared * e[0] * e[1] + ion_squared * i[0] * i[1];
  moment[moment_component::momentum_y] = electron_squared * e[0] * e[2] + ion_squared * i[0] * i[2];
  moment[moment_component::momentum_z] = electron_squared * e[0] * e[3] + ion_squared * i[0] * i[3];
  moment[moment_component::stress_xx] =
      electron_linear * (e[0] * e[1] * e[1] + e[4]) + ion_linear * (i[0] * i[1] * i[1] + i[4]);
  moment[moment_component::stress_yy] =
      electron_linear * (e[0] * e[2] * e[2] + e[4]) + ion_linear * (i[0] * i[2] * i[2] + i[4]);
  moment[moment_component::stress_zz] =
      electron_linear * (e[0] * e[3] * e[3] + e[4]) + ion_linear * (i[0] * i[3] * i[3] + i[4]);
  moment[moment_component::stress_xy] =
      electron_linear * e[0] * e[1] * e[2] + ion_linear * i[0] * i[1] * i[2];
  moment[moment_component::stress_yz] =
      electron_linear * e[0] * e[2] * e[3] + ion_linear * i[0] * i[2] * i[3];
  moment[moment_component::stress_zx] =
      electron_linear * e[0] * e[1] * e[3] + ion_linear * i[0] * i[1] * i[3];
}

/// add the Ohm moments of the two fluids to ohm_moment[num_moment_components]
inline void accumulate_fluid_moment(const float64 fluid[num_fluid_components],
                                    float64 ion_charge_to_mass, float64 electron_charge_to_mass,
                                    float64 ohm_moment[num_moment_components])
{
  float64 m[num_moment_components];
  fluid_to_moment(fluid, ion_charge_to_mass, electron_charge_to_mass, m);
  for (int component = 0; component < num_moment_components; ++component) {
    ohm_moment[component] += m[component];
  }
}

///
/// add the Ohm moments of the kinetic species to ohm_moment[num_moment_components]:
/// moment[num_species * num_moment_components] holds the moments of each species in the cell, and
/// charge_to_mass[num_species] their charge-to-mass ratios
///
inline void accumulate_kinetic_moments(int num_species, const float64* moment,
                                       const float64* charge_to_mass,
                                       float64        ohm_moment[num_moment_components])
{
  for (int species = 0; species < num_species; ++species) {
    const float64 linear  = charge_to_mass[species];
    const float64 squared = linear * charge_to_mass[species];
    for (int component = 0; component < num_moment_components; ++component) {
      const float64 weight = component <= moment_component::momentum_z ? squared : linear;
      ohm_moment[component] += weight * moment[species * num_moment_components + component];
    }
  }
}

///
/// Ohm's law system of one chunk: the Ohm moments and the source term, with the work arrays that
/// hold them. The arrays are scratch: they are not saved in checkpoints and are recomputed every
/// stage.
///
class OhmSystem
{
public:
  nix::Array4D<float64> moment; ///< Ohm moments of fluids and kinetic species [z, y, x, c]
  nix::Array4D<float64> source; ///< source term of Ohm's law [z, y, x, c]

  /// allocate the work arrays for a chunk of dims cells with boundary_margin ghost cells;
  /// has_dim (z, y, x) tells the dimensions with extent
  void allocate(const int dims[3], int boundary_margin, const bool has_dim[3])
  {
    for (int dim = 0; dim < 3; ++dim) {
      stride[dim] = has_dim[dim] ? 1 : 0;
    }
    Lbz = Lby = Lbx = boundary_margin;
    Ubz             = boundary_margin + dims[0] - 1;
    Uby             = boundary_margin + dims[1] - 1;
    Ubx             = boundary_margin + dims[2] - 1;

    const size_t nz = dims[0] + 2 * boundary_margin;
    const size_t ny = dims[1] + 2 * boundary_margin;
    const size_t nx = dims[2] + 2 * boundary_margin;
    moment.resize({nz, ny, nx, num_moment_components});
    source.resize({nz, ny, nx, num_ohm_source_components});
    moment.fill(0);
    source.fill(0);
  }

  ///
  /// Ohm moments in the interior cells from the two fluids of fluid and, if num_species > 0, the
  /// kinetic moments moment_kinetic of the species with charge-to-mass ratios charge_to_mass
  ///
  void compute_moment(const nix::Array4D<float64>& fluid,
                      const nix::Array5D<float64>& moment_kinetic, int num_species,
                      const float64* charge_to_mass, float64 ion_charge_to_mass,
                      float64 electron_charge_to_mass)
  {
    moment.fill(0);
    for (int iz = Lbz; iz <= Ubz; ++iz) {
      for (int iy = Lby; iy <= Uby; ++iy) {
        for (int ix = Lbx; ix <= Ubx; ++ix) {
          float64* m = &moment(iz, iy, ix, 0);
          accumulate_fluid_moment(&fluid(iz, iy, ix, 0), ion_charge_to_mass,
                                  electron_charge_to_mass, m);
          if (num_species > 0) {
            accumulate_kinetic_moments(num_species, &moment_kinetic(iz, iy, ix, 0, 0),
                                       charge_to_mass, m);
          }
        }
      }
    }
  }

  /// source term in the interior cells from the moments (with their halo) and the cell field
  void compute_source(const nix::Array4D<float64>& field_cell, float64 light_speed,
                      float64 spacing_x, float64 spacing_y, float64 spacing_z)
  {
    auto&     m  = moment;
    const int sz = stride[0];
    const int sy = stride[1];
    const int sx = stride[2];
    for (int iz = Lbz; iz <= Ubz; ++iz) {
      for (int iy = Lby; iy <= Uby; ++iy) {
        for (int ix = Lbx; ix <= Ubx; ++ix) {
          construct_ohm_source(&m(iz, iy, ix, 0), &field_cell(iz, iy, ix, 0), light_speed,
                               spacing_x, spacing_y, spacing_z, &m(iz, iy, ix + sx, 0),
                               &m(iz, iy, ix - sx, 0), &m(iz, iy + sy, ix, 0),
                               &m(iz, iy - sy, ix, 0), &m(iz + sz, iy, ix, 0),
                               &m(iz - sz, iy, ix, 0), &source(iz, iy, ix, 0));
        }
      }
    }
  }

  ///
  /// the system for the solver, with the unknown electric field in electric_field and the global
  /// index (z, y, x) of the first interior cell
  ///
  OhmSystemView view(nix::Array4D<float64>& electric_field, const std::array<int, 3>& offset)
  {
    return {electric_field, source, Lbx, Ubx, Lby, Uby, Lbz, Ubz, offset};
  }

private:
  int Lbz, Ubz, Lby, Uby, Lbx, Ubx;
  int stride[3]; ///< neighbor offset along z, y, x (0 without extent)
};

} // namespace hybrid::engine

#endif
