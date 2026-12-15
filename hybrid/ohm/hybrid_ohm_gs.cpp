// -*- C++ -*-
#include "hybrid_ohm_gs.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace hybrid
{
namespace
{
struct GsWorkspace {
  nix::Array4D<float64>& field;
  nix::Array4D<float64>& source;
  int                    Lbx;
  int                    Ubx;
  int                    Lby;
  int                    Uby;
  int                    Lbz;
  int                    Ubz;
};

void gs_forward_sweep(GsWorkspace& workspace, const OhmCoefficients& coeff)
{
  auto& eb  = workspace.field;
  auto& src = workspace.source;
  for (int iz = workspace.Lbz; iz <= workspace.Ubz; ++iz) {
    for (int iy = workspace.Lby; iy <= workspace.Uby; ++iy) {
      for (int ix = workspace.Lbx; ix <= workspace.Ubx; ++ix) {
        const float64 coeff_denom = src(iz, iy, ix, 0) + coeff.diagonal_minus_2_laplacian;
        eb(iz, iy, ix, 0)         = (src(iz, iy, ix, 1) +
                             coeff.laplacian_x * (eb(iz, iy, ix - 1, 0) + eb(iz, iy, ix + 1, 0)) +
                             coeff.laplacian_y * (eb(iz, iy - 1, ix, 0) + eb(iz, iy + 1, ix, 0)) +
                             coeff.laplacian_z * (eb(iz - 1, iy, ix, 0) + eb(iz + 1, iy, ix, 0))) /
                            coeff_denom;
        eb(iz, iy, ix, 1) = (src(iz, iy, ix, 2) +
                             coeff.laplacian_x * (eb(iz, iy, ix - 1, 1) + eb(iz, iy, ix + 1, 1)) +
                             coeff.laplacian_y * (eb(iz, iy - 1, ix, 1) + eb(iz, iy + 1, ix, 1)) +
                             coeff.laplacian_z * (eb(iz - 1, iy, ix, 1) + eb(iz + 1, iy, ix, 1))) /
                            coeff_denom;
        eb(iz, iy, ix, 2) = (src(iz, iy, ix, 3) +
                             coeff.laplacian_x * (eb(iz, iy, ix - 1, 2) + eb(iz, iy, ix + 1, 2)) +
                             coeff.laplacian_y * (eb(iz, iy - 1, ix, 2) + eb(iz, iy + 1, ix, 2)) +
                             coeff.laplacian_z * (eb(iz - 1, iy, ix, 2) + eb(iz + 1, iy, ix, 2))) /
                            coeff_denom;
      }
    }
  }
}

void gs_backward_sweep(GsWorkspace& workspace, const OhmCoefficients& coeff)
{
  auto& eb  = workspace.field;
  auto& src = workspace.source;
  for (int iz = workspace.Ubz; iz >= workspace.Lbz; --iz) {
    for (int iy = workspace.Uby; iy >= workspace.Lby; --iy) {
      for (int ix = workspace.Ubx; ix >= workspace.Lbx; --ix) {
        const float64 coeff_denom = src(iz, iy, ix, 0) + coeff.diagonal_minus_2_laplacian;
        eb(iz, iy, ix, 0)         = (src(iz, iy, ix, 1) +
                             coeff.laplacian_x * (eb(iz, iy, ix - 1, 0) + eb(iz, iy, ix + 1, 0)) +
                             coeff.laplacian_y * (eb(iz, iy - 1, ix, 0) + eb(iz, iy + 1, ix, 0)) +
                             coeff.laplacian_z * (eb(iz - 1, iy, ix, 0) + eb(iz + 1, iy, ix, 0))) /
                            coeff_denom;
        eb(iz, iy, ix, 1) = (src(iz, iy, ix, 2) +
                             coeff.laplacian_x * (eb(iz, iy, ix - 1, 1) + eb(iz, iy, ix + 1, 1)) +
                             coeff.laplacian_y * (eb(iz, iy - 1, ix, 1) + eb(iz, iy + 1, ix, 1)) +
                             coeff.laplacian_z * (eb(iz - 1, iy, ix, 1) + eb(iz + 1, iy, ix, 1))) /
                            coeff_denom;
        eb(iz, iy, ix, 2) = (src(iz, iy, ix, 3) +
                             coeff.laplacian_x * (eb(iz, iy, ix - 1, 2) + eb(iz, iy, ix + 1, 2)) +
                             coeff.laplacian_y * (eb(iz, iy - 1, ix, 2) + eb(iz, iy + 1, ix, 2)) +
                             coeff.laplacian_z * (eb(iz - 1, iy, ix, 2) + eb(iz + 1, iy, ix, 2))) /
                            coeff_denom;
      }
    }
  }
}

std::pair<float64, float64> gs_local_residual(const GsWorkspace&     workspace,
                                              const OhmCoefficients& coeff)
{
  auto&       eb        = workspace.field;
  const auto& src       = workspace.source;
  float64     error_sum = 0;
  float64     norm_sum  = 0;
  for (int iz = workspace.Lbz; iz <= workspace.Ubz; ++iz) {
    for (int iy = workspace.Lby; iy <= workspace.Uby; ++iy) {
      for (int ix = workspace.Lbx; ix <= workspace.Ubx; ++ix) {
        const float64 coefficient = src(iz, iy, ix, 0) + coeff.diagonal_minus_2_laplacian;
        const float64 laplacian_e0 =
            coeff.laplacian_x * (eb(iz, iy, ix - 1, 0) + eb(iz, iy, ix + 1, 0)) +
            coeff.laplacian_y * (eb(iz, iy - 1, ix, 0) + eb(iz, iy + 1, ix, 0)) +
            coeff.laplacian_z * (eb(iz - 1, iy, ix, 0) + eb(iz + 1, iy, ix, 0));
        const float64 laplacian_e1 =
            coeff.laplacian_x * (eb(iz, iy, ix - 1, 1) + eb(iz, iy, ix + 1, 1)) +
            coeff.laplacian_y * (eb(iz, iy - 1, ix, 1) + eb(iz, iy + 1, ix, 1)) +
            coeff.laplacian_z * (eb(iz - 1, iy, ix, 1) + eb(iz + 1, iy, ix, 1));
        const float64 laplacian_e2 =
            coeff.laplacian_x * (eb(iz, iy, ix - 1, 2) + eb(iz, iy, ix + 1, 2)) +
            coeff.laplacian_y * (eb(iz, iy - 1, ix, 2) + eb(iz, iy + 1, ix, 2)) +
            coeff.laplacian_z * (eb(iz - 1, iy, ix, 2) + eb(iz + 1, iy, ix, 2));

        const float64 ex = eb(iz, iy, ix, 0) * coefficient - (src(iz, iy, ix, 1) + laplacian_e0);
        const float64 ey = eb(iz, iy, ix, 1) * coefficient - (src(iz, iy, ix, 2) + laplacian_e1);
        const float64 ez = eb(iz, iy, ix, 2) * coefficient - (src(iz, iy, ix, 3) + laplacian_e2);

        error_sum += ex * ex + ey * ey + ez * ez;
        norm_sum += src(iz, iy, ix, 1) * src(iz, iy, ix, 1) +
                    src(iz, iy, ix, 2) * src(iz, iy, ix, 2) +
                    src(iz, iy, ix, 3) * src(iz, iy, ix, 3);
      }
    }
  }
  return {error_sum, norm_sum};
}

GsWorkspace make_workspace(const engine::OhmSystemView& system)
{
  return {system.electric_field,
          system.source,
          system.Lbx,
          system.Ubx,
          system.Lby,
          system.Uby,
          system.Lbz,
          system.Ubz};
}
} // namespace

int HybridOhmGs::update_mapping(elliptic::ChunkAccessor& accessor)
{
  static_cast<void>(accessor);
  return 0;
}

int HybridOhmGs::copy_chunk_to_src(elliptic::ChunkAccessor& accessor)
{
  // the iteration works in place
  return accessor.get_num_grids_total();
}

int HybridOhmGs::copy_sol_to_chunk(elliptic::ChunkAccessor& accessor)
{
  return accessor.get_num_grids_total();
}

int HybridOhmGs::solve(elliptic::ChunkAccessor& accessor)
{
  auto* ohm_accessor = as_ohm_accessor(accessor);
  if (ohm_accessor == nullptr) {
    return 1;
  }
  auto&      systems    = *ohm_accessor;
  const int  num_chunks = systems.get_num_chunks();
  const auto sweep      = [&](auto&& kernel) {
    for (int i = 0; i < num_chunks; ++i) {
      GsWorkspace workspace = make_workspace(systems.get_system(i));
      kernel(workspace);
    }
  };

  stats = {};
  for (int iteration = 1; iteration <= config.max_iterations; ++iteration) {
    sweep([&](GsWorkspace& workspace) { gs_forward_sweep(workspace, coefficients); });
    systems.exchange_electric();
    sweep([&](GsWorkspace& workspace) { gs_backward_sweep(workspace, coefficients); });
    systems.exchange_electric();

    float64 local_error_sum = 0;
    float64 local_norm_sum  = 0;
    sweep([&](GsWorkspace& workspace) {
      const auto [error_sum, norm_sum] = gs_local_residual(workspace, coefficients);
      local_error_sum += error_sum;
      local_norm_sum += norm_sum;
    });
    float64 sums[2] = {local_error_sum, local_norm_sum};
    systems.allreduce_sum(sums, 2);
    const auto [error_sum, norm_sum] = sums;
    stats.iterations                 = iteration;
    stats.residual_norm              = std::sqrt(error_sum);
    stats.source_norm                = std::sqrt(norm_sum);
    stats.relative_residual          = stats.residual_norm / (stats.source_norm + 1.0e-32);
    if (!std::isfinite(stats.relative_residual)) {
      throw std::runtime_error("Hybrid GS produced a non-finite residual");
    }
    if (stats.relative_residual < config.tolerance) {
      stats.converged = true;
    }
    if (monitor) {
      monitor(iteration, stats);
    }
    if (stats.converged) {
      return 0;
    }
  }
  return 0;
}
} // namespace hybrid
