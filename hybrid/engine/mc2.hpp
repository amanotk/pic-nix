// -*- C++ -*-
#ifndef _HYBRID_ENGINE_MC2_HPP_
#define _HYBRID_ENGINE_MC2_HPP_

#include "engine/fluid_primitives.hpp"
#include "engine/rk3.hpp"
#include "hybrid.hpp"

#include "nix/array_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace hybrid::engine
{
struct GridSpacing {
  float64 x;
  float64 y;
  float64 z;
};

inline float64 magnetic_cell_to_face(int component, float64 cell, float64 forward_cell)
{
  if (component < field_component::magnetic_x || component > field_component::magnetic_z) {
    throw std::out_of_range("Hybrid magnetic interpolation component must be Bx, By, or Bz");
  }
  return 0.5 * (cell + forward_cell);
}

inline float64 magnetic_face_to_cell(int component, float64 face, float64 backward_face)
{
  if (component < field_component::magnetic_x || component > field_component::magnetic_z) {
    throw std::out_of_range("Hybrid magnetic interpolation component must be Bx, By, or Bz");
  }
  return 0.5 * (face + backward_face);
}

inline float64 edge_electric_average(float64 value00, float64 value01, float64 value10,
                                     float64 value11)
{
  return 0.25 * (value00 + value01 + value10 + value11);
}

/// c * rot(B) / (4 pi) at a cell from the cell fields of its six neighbors
inline void curl_magnetic(const float64 x_plus[num_field_components],
                          const float64 x_minus[num_field_components],
                          const float64 y_plus[num_field_components],
                          const float64 y_minus[num_field_components],
                          const float64 z_plus[num_field_components],
                          const float64 z_minus[num_field_components], const GridSpacing& spacing,
                          float64 light_speed, float64 curl[num_vector_components])
{
  const float64 cdx = 0.5 * light_speed / spacing.x / nix::math::pi4;
  const float64 cdy = 0.5 * light_speed / spacing.y / nix::math::pi4;
  const float64 cdz = 0.5 * light_speed / spacing.z / nix::math::pi4;
  curl[0] = cdy * (y_plus[field_component::magnetic_z] - y_minus[field_component::magnetic_z]) -
            cdz * (z_plus[field_component::magnetic_y] - z_minus[field_component::magnetic_y]);
  curl[1] = cdz * (z_plus[field_component::magnetic_x] - z_minus[field_component::magnetic_x]) -
            cdx * (x_plus[field_component::magnetic_z] - x_minus[field_component::magnetic_z]);
  curl[2] = cdx * (x_plus[field_component::magnetic_y] - x_minus[field_component::magnetic_y]) -
            cdy * (y_plus[field_component::magnetic_x] - y_minus[field_component::magnetic_x]);
}

/// constrained-transport update of the face magnetic field from the edge electric field
inline void constrained_transport_magnetic(const float64 baseline[num_field_components],
                                           const float64 edge_electric[num_field_components],
                                           const float64 x_minus_electric[num_field_components],
                                           const float64 y_minus_electric[num_field_components],
                                           const float64 z_minus_electric[num_field_components],
                                           const GridSpacing& spacing, float64 light_speed,
                                           float64 time_step,
                                           float64 magnetic[num_vector_components])
{
  const float64 cdtx = light_speed * time_step / spacing.x;
  const float64 cdty = light_speed * time_step / spacing.y;
  const float64 cdtz = light_speed * time_step / spacing.z;
  magnetic[0]        = baseline[field_component::magnetic_x] -
                cdty * (edge_electric[field_component::electric_z] -
                        y_minus_electric[field_component::electric_z]) +
                cdtz * (edge_electric[field_component::electric_y] -
                        z_minus_electric[field_component::electric_y]);
  magnetic[1] = baseline[field_component::magnetic_y] -
                cdtz * (edge_electric[field_component::electric_x] -
                        z_minus_electric[field_component::electric_x]) +
                cdtx * (edge_electric[field_component::electric_z] -
                        x_minus_electric[field_component::electric_z]);
  magnetic[2] = baseline[field_component::magnetic_z] -
                cdtx * (edge_electric[field_component::electric_y] -
                        x_minus_electric[field_component::electric_y]) +
                cdty * (edge_electric[field_component::electric_x] -
                        y_minus_electric[field_component::electric_x]);
}
struct Mc2Reconstruction {
  float64 left;
  float64 right;
};

inline float64 limiter_sign(float64 value)
{
  return std::copysign(1.0, value);
}

inline float64 mc2_limiter(float64 a, float64 b)
{
  return 0.5 * (limiter_sign(a) + limiter_sign(b)) *
         std::min({2 * std::abs(a), 2 * std::abs(b), 0.5 * std::abs(a + b)});
}

inline Mc2Reconstruction mc2_reconstruct(float64 minus, float64 center, float64 plus)
{
  const float64 slope = mc2_limiter(center - minus, plus - center);
  return {center + 0.5 * slope, center - 0.5 * slope};
}

inline float64 reciprocal_hll_speed(float64 phase_max, float64 phase_min)
{
  const float64 speed_sum = phase_max + phase_min;
  if (!std::isfinite(phase_max) || !std::isfinite(phase_min) || phase_max < 0 || phase_min < 0 ||
      speed_sum <= 0) {
    throw std::invalid_argument("Hybrid HLL phase speeds must be finite, nonnegative, and nonzero");
  }
  return 1.0 / speed_sum;
}

///
/// HLL flux of the conservative variables (times the time step) and HLL field at a face along
/// direction, from the reconstructed left and right states (arrays of engine/fluid_primitives.hpp)
///
inline void hll_fluid_flux(int direction, const float64 left_fluid[num_fluid_components],
                           const float64 left_field[num_field_components],
                           const float64 right_fluid[num_fluid_components],
                           const float64 right_field[num_field_components], float64 phase_max,
                           float64 phase_min, float64 time_step, const FluidParameters& parameters,
                           float64 flux[num_conserved_components],
                           float64 field[num_field_components])
{
  if (direction < 0 || direction >= num_phase_directions) {
    throw std::out_of_range("Hybrid HLL fluid direction must be 0, 1, or 2");
  }
  const float64 reciprocal_speed = reciprocal_hll_speed(phase_max, phase_min);
  float64       left_flux[num_conserved_components];
  float64       right_flux[num_conserved_components];
  float64       left_conserved[num_conserved_components];
  float64       right_conserved[num_conserved_components];
  physical_flux(direction, left_fluid, left_field, parameters, left_flux);
  physical_flux(direction, right_fluid, right_field, parameters, right_flux);
  conservative(left_fluid, left_field, parameters, left_conserved);
  conservative(right_fluid, right_field, parameters, right_conserved);

  for (int component = 0; component < num_conserved_components; ++component) {
    flux[component] =
        (phase_max * left_flux[component] + phase_min * right_flux[component] -
         phase_max * phase_min * (right_conserved[component] - left_conserved[component])) *
        reciprocal_speed * time_step;
  }
  for (int component = 0; component < num_field_components; ++component) {
    field[component] =
        (phase_max * left_field[component] + phase_min * right_field[component]) * reciprocal_speed;
  }
}

inline float64 hll_edge_electric_positive(float64 left_electric, float64 right_electric,
                                          float64 left_magnetic, float64 right_magnetic,
                                          float64 phase_max, float64 phase_min, float64 light_speed)
{
  if (!std::isfinite(light_speed) || light_speed == 0) {
    throw std::invalid_argument("Hybrid edge-electric HLL requires finite nonzero light speed");
  }
  const float64 reciprocal_speed       = reciprocal_hll_speed(phase_max, phase_min);
  const float64 reciprocal_light_speed = 1.0 / light_speed;
  return (0.5 * (phase_max * left_electric + phase_min * right_electric) +
          reciprocal_light_speed * phase_max * phase_min * (right_magnetic - left_magnetic)) *
         reciprocal_speed;
}

inline float64 hll_edge_electric_negative(float64 left_electric, float64 right_electric,
                                          float64 left_magnetic, float64 right_magnetic,
                                          float64 phase_max, float64 phase_min, float64 light_speed)
{
  if (!std::isfinite(light_speed) || light_speed == 0) {
    throw std::invalid_argument("Hybrid edge-electric HLL requires finite nonzero light speed");
  }
  const float64 reciprocal_speed       = reciprocal_hll_speed(phase_max, phase_min);
  const float64 reciprocal_light_speed = 1.0 / light_speed;
  return (0.5 * (phase_max * left_electric + phase_min * right_electric) -
          reciprocal_light_speed * phase_max * phase_min * (right_magnetic - left_magnetic)) *
         reciprocal_speed;
}

inline std::array<float64, 2> mc2_face_pair(const nix::Array4D<float64>& array, int direction,
                                            int iz, int iy, int ix, int component, int stride = 1)
{
  // stride 0 along a dimension without extent: the reconstruction of a constant is exact
  const auto value = [&](int offset) {
    offset *= stride;
    return array(iz + (direction == 2 ? offset : 0), iy + (direction == 1 ? offset : 0),
                 ix + (direction == 0 ? offset : 0), component);
  };
  return {mc2_reconstruct(value(-1), value(0), value(1)).left,
          mc2_reconstruct(value(0), value(1), value(2)).right};
}

///
/// MC2 scheme for the fluid and the magnetic field (legacy MC2 and the constrained-transport update
/// of the integrators). It owns its work arrays, which are scratch: they are not saved in
/// checkpoints and are recomputed every stage.
///
class Mc2Solver
{
public:
  nix::Array5D<float64> phase_face;    ///< maximum phase speeds at faces [z, y, x, dir, branch]
  nix::Array4D<float64> face_field_x;  ///< HLL field at x faces
  nix::Array4D<float64> face_field_y;  ///< HLL field at y faces
  nix::Array4D<float64> face_field_z;  ///< HLL field at z faces
  nix::Array5D<float64> fluid_flux;    ///< HLL fluid flux times the time step [z, y, x, dir, c]
  nix::Array4D<float64> edge_electric; ///< electric field at cell edges (components 0-2)

  /// allocate the work arrays for a chunk of dims cells with boundary_margin ghost cells;
  /// has_dim (z, y, x) tells the dimensions with extent
  void allocate(const int dims[3], int boundary_margin, const bool has_dim[3])
  {
    Lbz = Lby = Lbx = boundary_margin;
    Ubz             = boundary_margin + dims[0] - 1;
    Uby             = boundary_margin + dims[1] - 1;
    Ubx             = boundary_margin + dims[2] - 1;

    const size_t nz = dims[0] + 2 * boundary_margin;
    const size_t ny = dims[1] + 2 * boundary_margin;
    const size_t nx = dims[2] + 2 * boundary_margin;

    // Along a dimension without extent, every ghost layer of the input holds a copy of the
    // interior one. The solver therefore works on the interior layer only and reads its
    // neighbors there with stride 0, which gives the same result as reading the copies.
    const int lower[3] = {Lbz, Lby, Lbx};
    const int upper[3] = {Ubz, Uby, Ubx};
    const int size[3]  = {static_cast<int>(nz), static_cast<int>(ny), static_cast<int>(nx)};
    for (int dim = 0; dim < 3; ++dim) {
      stride[dim]     = has_dim[dim] ? 1 : 0;
      all_begin[dim]  = has_dim[dim] ? 0 : lower[dim];
      all_end[dim]    = has_dim[dim] ? size[dim] - 1 : upper[dim];
      face_begin[dim] = has_dim[dim] ? lower[dim] - 1 : lower[dim];
    }
    phase_face.resize({nz, ny, nx, num_phase_directions, num_phase_branches});
    face_field_x.resize({nz, ny, nx, num_field_components});
    face_field_y.resize({nz, ny, nx, num_field_components});
    face_field_z.resize({nz, ny, nx, num_field_components});
    fluid_flux.resize({nz, ny, nx, num_phase_directions, num_conserved_components});
    edge_electric.resize({nz, ny, nx, num_field_components});
    phase_face.fill(0);
    face_field_x.fill(0);
    face_field_y.fill(0);
    face_field_z.fill(0);
    fluid_flux.fill(0);
    edge_electric.fill(0);
  }

  /// maximum phase speeds at the faces from the cell values phase_cell (with its halo)
  void compute_phase_face(const nix::Array5D<float64>& phase_cell)
  {
    const int sz = stride[0];
    const int sy = stride[1];
    const int sx = stride[2];

    // x-direction faces: max of the two adjacent cells
    for (int iz = all_begin[0]; iz <= all_end[0]; ++iz) {
      for (int iy = all_begin[1]; iy <= all_end[1]; ++iy) {
        for (int ix = face_begin[2]; ix <= Ubx; ++ix) {
          phase_face(iz, iy, ix, 0, 0) =
              std::max(phase_cell(iz, iy, ix, 0, 0), phase_cell(iz, iy, ix + sx, 0, 0));
          phase_face(iz, iy, ix, 0, 1) =
              std::max(phase_cell(iz, iy, ix, 0, 1), phase_cell(iz, iy, ix + sx, 0, 1));
        }
      }
    }
    // y-direction faces
    for (int iz = all_begin[0]; iz <= all_end[0]; ++iz) {
      for (int iy = face_begin[1]; iy <= Uby; ++iy) {
        for (int ix = all_begin[2]; ix <= all_end[2]; ++ix) {
          phase_face(iz, iy, ix, 1, 0) =
              std::max(phase_cell(iz, iy, ix, 1, 0), phase_cell(iz, iy + sy, ix, 1, 0));
          phase_face(iz, iy, ix, 1, 1) =
              std::max(phase_cell(iz, iy, ix, 1, 1), phase_cell(iz, iy + sy, ix, 1, 1));
        }
      }
    }
    // z-direction faces
    for (int iz = face_begin[0]; iz <= Ubz; ++iz) {
      for (int iy = all_begin[1]; iy <= all_end[1]; ++iy) {
        for (int ix = all_begin[2]; ix <= all_end[2]; ++ix) {
          phase_face(iz, iy, ix, 2, 0) =
              std::max(phase_cell(iz, iy, ix, 2, 0), phase_cell(iz + sz, iy, ix, 2, 0));
          phase_face(iz, iy, ix, 2, 1) =
              std::max(phase_cell(iz, iy, ix, 2, 1), phase_cell(iz + sz, iy, ix, 2, 1));
        }
      }
    }
  }

  /// HLL fluid fluxes (times time_step) and HLL fields at the faces from the MC2-reconstructed
  /// primitive variables fluid and the cell field field_cell; the normal magnetic field is that of
  /// field_staggered
  void compute_face_fluxes(const nix::Array4D<float64>& fluid,
                           const nix::Array4D<float64>& field_cell,
                           const nix::Array4D<float64>& field_staggered, float64 time_step,
                           const FluidParameters& parameters)
  {
    fluid_flux.fill(0);
    face_field_x.fill(0);
    face_field_y.fill(0);
    face_field_z.fill(0);

    for (int direction = 0; direction < num_phase_directions; ++direction) {
      auto&     face_field = direction == 0   ? face_field_x
                             : direction == 1 ? face_field_y
                                              : face_field_z;
      const int z_begin    = direction == 2 ? face_begin[0] : all_begin[0];
      const int z_end      = direction == 2 ? Ubz : all_end[0];
      const int y_begin    = direction == 1 ? face_begin[1] : all_begin[1];
      const int y_end      = direction == 1 ? Uby : all_end[1];
      const int x_begin    = direction == 0 ? face_begin[2] : all_begin[2];
      const int x_end      = direction == 0 ? Ubx : all_end[2];
      const int step       = stride[2 - direction];

      for (int iz = z_begin; iz <= z_end; ++iz) {
        for (int iy = y_begin; iy <= y_end; ++iy) {
          for (int ix = x_begin; ix <= x_end; ++ix) {
            float64 left_fluid[num_fluid_components]  = {};
            float64 right_fluid[num_fluid_components] = {};
            float64 left_field[num_field_components]  = {};
            float64 right_field[num_field_components] = {};
            for (int component = 0; component < num_fluid_components; ++component) {
              const auto reconstructed =
                  mc2_face_pair(fluid, direction, iz, iy, ix, component, step);
              left_fluid[component]  = reconstructed[0];
              right_fluid[component] = reconstructed[1];
            }
            for (int component = 0; component < num_field_components; ++component) {
              if (component == field_component::electric_x + direction) {
                continue;
              }
              if (component == field_component::magnetic_x + direction) {
                const auto normal      = field_staggered(iz, iy, ix, component);
                left_field[component]  = normal;
                right_field[component] = normal;
              } else {
                const auto reconstructed =
                    mc2_face_pair(field_cell, direction, iz, iy, ix, component, step);
                left_field[component]  = reconstructed[0];
                right_field[component] = reconstructed[1];
              }
            }
            float64* flux  = &fluid_flux(iz, iy, ix, direction, 0);
            float64* field = &face_field(iz, iy, ix, 0);
            hll_fluid_flux(direction, left_fluid, left_field, right_fluid, right_field,
                           phase_face(iz, iy, ix, direction, 0),
                           phase_face(iz, iy, ix, direction, 1), time_step, parameters, flux,
                           field);
            for (int component = 0; component < num_conserved_components; ++component) {
              if (!std::isfinite(flux[component])) {
                throw std::runtime_error("Hybrid MC2 produced non-finite fluid flux");
              }
            }
            for (int component = 0; component < num_field_components; ++component) {
              if (!std::isfinite(field[component])) {
                throw std::runtime_error("Hybrid MC2 produced non-finite face field");
              }
            }
          }
        }
      }
    }
  }

  /// HLL electric field at the cell edges (edge_electric) from the face fields and phase speeds
  void compute_edge_electric(float64 light_speed)
  {
    edge_electric.fill(0);
    const auto phase_average = [&](int direction, int branch, int iz0, int iy0, int ix0, int iz1,
                                   int iy1, int ix1) {
      return 0.5 * (phase_face(iz0, iy0, ix0, direction, branch) +
                    phase_face(iz1, iy1, ix1, direction, branch));
    };
    const auto positive = [&](const nix::Array4D<float64>& array, int direction, int iz, int iy,
                              int ix, int electric_component, int magnetic_component,
                              float64 phase_max, float64 phase_min) {
      const int  step     = stride[2 - direction];
      const auto electric = mc2_face_pair(array, direction, iz, iy, ix, electric_component, step);
      const auto magnetic = mc2_face_pair(array, direction, iz, iy, ix, magnetic_component, step);
      return hll_edge_electric_positive(electric[0], electric[1], magnetic[0], magnetic[1],
                                        phase_max, phase_min, light_speed);
    };
    const auto negative = [&](const nix::Array4D<float64>& array, int direction, int iz, int iy,
                              int ix, int electric_component, int magnetic_component,
                              float64 phase_max, float64 phase_min) {
      const int  step     = stride[2 - direction];
      const auto electric = mc2_face_pair(array, direction, iz, iy, ix, electric_component, step);
      const auto magnetic = mc2_face_pair(array, direction, iz, iy, ix, magnetic_component, step);
      return hll_edge_electric_negative(electric[0], electric[1], magnetic[0], magnetic[1],
                                        phase_max, phase_min, light_speed);
    };

    const int sz = stride[0];
    const int sy = stride[1];
    const int sx = stride[2];
    for (int iz = face_begin[0]; iz <= Ubz; ++iz) {
      for (int iy = face_begin[1]; iy <= Uby; ++iy) {
        for (int ix = face_begin[2]; ix <= Ubx; ++ix) {
          auto vmax = phase_average(0, 0, iz, iy, ix, iz, iy + sy, ix);
          auto vmin = phase_average(0, 1, iz, iy, ix, iz, iy + sy, ix);
          edge_electric(iz, iy, ix, field_component::electric_z) +=
              positive(face_field_y, 0, iz, iy, ix, field_component::electric_z,
                       field_component::magnetic_y, vmax, vmin);
          vmax = phase_average(0, 0, iz, iy, ix, iz + sz, iy, ix);
          vmin = phase_average(0, 1, iz, iy, ix, iz + sz, iy, ix);
          edge_electric(iz, iy, ix, field_component::electric_y) +=
              negative(face_field_z, 0, iz, iy, ix, field_component::electric_y,
                       field_component::magnetic_z, vmax, vmin);

          vmax = phase_average(1, 0, iz, iy, ix, iz + sz, iy, ix);
          vmin = phase_average(1, 1, iz, iy, ix, iz + sz, iy, ix);
          edge_electric(iz, iy, ix, field_component::electric_x) +=
              positive(face_field_z, 1, iz, iy, ix, field_component::electric_x,
                       field_component::magnetic_z, vmax, vmin);
          vmax = phase_average(1, 0, iz, iy, ix, iz, iy, ix + sx);
          vmin = phase_average(1, 1, iz, iy, ix, iz, iy, ix + sx);
          edge_electric(iz, iy, ix, field_component::electric_z) +=
              negative(face_field_x, 1, iz, iy, ix, field_component::electric_z,
                       field_component::magnetic_x, vmax, vmin);

          vmax = phase_average(2, 0, iz, iy, ix, iz, iy, ix + sx);
          vmin = phase_average(2, 1, iz, iy, ix, iz, iy, ix + sx);
          edge_electric(iz, iy, ix, field_component::electric_y) +=
              positive(face_field_x, 2, iz, iy, ix, field_component::electric_y,
                       field_component::magnetic_x, vmax, vmin);
          vmax = phase_average(2, 0, iz, iy, ix, iz, iy + sy, ix);
          vmin = phase_average(2, 1, iz, iy, ix, iz, iy + sy, ix);
          edge_electric(iz, iy, ix, field_component::electric_x) +=
              negative(face_field_y, 2, iz, iy, ix, field_component::electric_x,
                       field_component::magnetic_y, vmax, vmin);

          for (int component = 0; component < num_vector_components; ++component) {
            if (!std::isfinite(edge_electric(iz, iy, ix, component))) {
              throw std::runtime_error("Hybrid MC2 produced non-finite edge electric field");
            }
          }
        }
      }
    }
  }

  /// constrained-transport update of the staggered magnetic field from field_staggered into
  /// work_field_staggered, which also receives the edge electric field (needs the edge_electric
  /// halo)
  void advance_magnetic(const nix::Array4D<float64>& field_staggered,
                        nix::Array4D<float64>& work_field_staggered, const GridSpacing& spacing,
                        float64 light_speed, float64 delt)
  {
    auto&     e  = edge_electric;
    const int sz = stride[0];
    const int sy = stride[1];
    const int sx = stride[2];
    for (int iz = face_begin[0]; iz <= Ubz; ++iz) {
      for (int iy = face_begin[1]; iy <= Uby; ++iy) {
        for (int ix = face_begin[2]; ix <= Ubx; ++ix) {
          for (int component = 0; component < num_vector_components; ++component) {
            work_field_staggered(iz, iy, ix, component) = e(iz, iy, ix, component);
          }
          constrained_transport_magnetic(
              &field_staggered(iz, iy, ix, 0), &e(iz, iy, ix, 0), &e(iz, iy, ix - sx, 0),
              &e(iz, iy - sy, ix, 0), &e(iz - sz, iy, ix, 0), spacing, light_speed, delt,
              &work_field_staggered(iz, iy, ix, field_component::magnetic_x));
        }
      }
    }
  }

  /// RK3 stage of the constrained-transport update of the staggered magnetic field into
  /// work_field_staggered, which also receives the edge electric field (needs the edge_electric
  /// halo)
  void advance_magnetic_rk3(const nix::Array4D<float64>& field_staggered,
                            nix::Array4D<float64>& work_field_staggered, const GridSpacing& spacing,
                            float64 light_speed, float64 delt, const Rk3Coefficients& coefficients)
  {
    // legacy RK3::push_substep: B = c0 * B(n) + c1 * B + c2 * (-c dt rot E)
    const float64 cdtx = light_speed * delt * (1 / spacing.x);
    const float64 cdty = light_speed * delt * (1 / spacing.y);
    const float64 cdtz = light_speed * delt * (1 / spacing.z);
    const float64 c0   = coefficients.initial;
    const float64 c1   = coefficients.current;
    const float64 c2   = coefficients.increment;

    constexpr int ex = field_component::electric_x;
    constexpr int ey = field_component::electric_y;
    constexpr int ez = field_component::electric_z;
    constexpr int bx = field_component::magnetic_x;
    constexpr int by = field_component::magnetic_y;
    constexpr int bz = field_component::magnetic_z;

    auto&     e  = edge_electric;
    auto&     b  = work_field_staggered;
    const int sz = stride[0];
    const int sy = stride[1];
    const int sx = stride[2];
    for (int iz = face_begin[0]; iz <= Ubz; ++iz) {
      for (int iy = face_begin[1]; iy <= Uby; ++iy) {
        for (int ix = face_begin[2]; ix <= Ubx; ++ix) {
          // edge electric field of the stage
          for (int c = ex; c <= ez; ++c) {
            b(iz, iy, ix, c) = e(iz, iy, ix, c);
          }
          b(iz, iy, ix, bx) = c0 * field_staggered(iz, iy, ix, bx) + c1 * b(iz, iy, ix, bx) +
                              c2 * (-cdty * (e(iz, iy, ix, ez) - e(iz, iy - sy, ix, ez)) +
                                    cdtz * (e(iz, iy, ix, ey) - e(iz - sz, iy, ix, ey)));
          b(iz, iy, ix, by) = c0 * field_staggered(iz, iy, ix, by) + c1 * b(iz, iy, ix, by) +
                              c2 * (-cdtz * (e(iz, iy, ix, ex) - e(iz - sz, iy, ix, ex)) +
                                    cdtx * (e(iz, iy, ix, ez) - e(iz, iy, ix - sx, ez)));
          b(iz, iy, ix, bz) = c0 * field_staggered(iz, iy, ix, bz) + c1 * b(iz, iy, ix, bz) +
                              c2 * (-cdtx * (e(iz, iy, ix, ey) - e(iz, iy, ix - sx, ey)) +
                                    cdty * (e(iz, iy, ix, ex) - e(iz, iy - sy, ix, ex)));
        }
      }
    }
  }

private:
  int stride[3]     = {1, 1, 1}; ///< neighbor offset along z, y, x (0 without extent)
  int all_begin[3]  = {};        ///< first cell along z, y, x including ghost cells
  int all_end[3]    = {};        ///< last cell along z, y, x including ghost cells
  int face_begin[3] = {};        ///< first face (lower ghost face) along z, y, x
  int Lbz           = 0;
  int Ubz           = 0;
  int Lby           = 0;
  int Uby           = 0;
  int Lbx           = 0;
  int Ubx           = 0;
};
} // namespace hybrid::engine

#endif
