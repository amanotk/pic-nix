// -*- C++ -*-
#include "hybrid_ohm_ssor2.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace hybrid
{
namespace
{
struct Ssor2Workspace {
  nix::Array4D<float64>& field;
  nix::Array4D<float64>& source;
  int                    Lbx;
  int                    Ubx;
  int                    Lby;
  int                    Uby;
  int                    Lbz;
  int                    Ubz;
};

void ssor2_forward_sweep(Ssor2Workspace& workspace, const OhmCoefficients& coeff)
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

void ssor2_backward_sweep(Ssor2Workspace& workspace, const OhmCoefficients& coeff)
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

std::pair<float64, float64> ssor2_local_residual(const Ssor2Workspace&  workspace,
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

Ssor2Workspace make_workspace(const engine::OhmSystemView& system)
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

int HybridOhmSsor2::update_mapping(elliptic::ChunkAccessor& accessor)
{
  static_cast<void>(accessor);
  return 0;
}

int HybridOhmSsor2::copy_chunk_to_src(elliptic::ChunkAccessor& accessor)
{
  // the iteration works in place
  return accessor.get_num_grids_total();
}

int HybridOhmSsor2::copy_sol_to_chunk(elliptic::ChunkAccessor& accessor)
{
  return accessor.get_num_grids_total();
}

int HybridOhmSsor2::solve(elliptic::ChunkAccessor& accessor)
{
  auto* ohm_accessor = as_ohm_accessor(accessor);
  if (ohm_accessor == nullptr) {
    return 1;
  }
  auto&      systems    = *ohm_accessor;
  const int  num_chunks = systems.get_num_chunks();
  const auto sweep      = [&](auto&& kernel) {
    for (int i = 0; i < num_chunks; ++i) {
      Ssor2Workspace workspace = make_workspace(systems.get_system(i));
      kernel(workspace);
    }
  };

  stats = {};
  for (int iteration = 1; iteration <= config.max_iterations; ++iteration) {
    sweep([&](Ssor2Workspace& workspace) { ssor2_forward_sweep(workspace, coefficients); });
    systems.exchange_electric();
    sweep([&](Ssor2Workspace& workspace) { ssor2_backward_sweep(workspace, coefficients); });
    systems.exchange_electric();

    float64 local_error_sum = 0;
    float64 local_norm_sum  = 0;
    sweep([&](Ssor2Workspace& workspace) {
      const auto [error_sum, norm_sum] = ssor2_local_residual(workspace, coefficients);
      local_error_sum += error_sum;
      local_norm_sum += norm_sum;
    });
    const auto [error_sum, norm_sum] = systems.allreduce_sum(local_error_sum, local_norm_sum);
    stats.iterations                 = iteration;
    stats.residual_norm              = std::sqrt(error_sum);
    stats.source_norm                = std::sqrt(norm_sum);
    stats.relative_residual          = stats.residual_norm / (stats.source_norm + 1.0e-32);
    if (!std::isfinite(stats.relative_residual)) {
      throw std::runtime_error("Hybrid SSOR2 produced a non-finite residual");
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
