// -*- C++ -*-
#include "ohm/hybrid_ohm_factory.hpp"
#include "test_hybrid_context.hpp"
#include "test_hybrid_data.hpp"
#include "test_hybrid_ohm_accessor.hpp"

#include "elliptic/elliptic.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>

namespace
{
std::array<float64, 3> exact_electric(int gz, int gy, int gx, const Dims3D& dims)
{
  const float64 x = 2 * nix::math::pi * gx / dims[2];
  const float64 y = 2 * nix::math::pi * gy / dims[1];
  const float64 z = 2 * nix::math::pi * gz / dims[0];
  return {0.7 + 0.2 * std::sin(x) + 0.1 * std::cos(y),
          -0.4 + 0.15 * std::cos(x + z) - 0.05 * std::sin(y),
          0.2 + 0.12 * std::sin(x - y) + 0.08 * std::cos(z)};
}

void exchange_rank4(hybrid::HybridChunk& chunk, nix::Array4D<float64>& array,
                    hybrid::BoundaryMode mode)
{
  chunk.boundary_pack(array, mode);
  chunk.boundary_begin(array, mode);
  chunk.boundary_end(array, mode);
  chunk.boundary_unpack(array, mode);
}

/// solve a manufactured periodic system on a chunk per rank with the solver of config
void solve_manufactured(const hybrid::OhmSolverConfig& config)
{
  const int      mpi_size = get_mpi_size();
  HybridTestGrid grid{{4, 4, 8}, {true, true, true}, {1, 1, mpi_size}, mpi_size};
  auto           context = build_hybrid_exchange_context(grid, false);
  auto&          chunk   = *context.chunk;
  auto           data    = hybrid_test::chunk_data(chunk);
  const auto     offset  = chunk.get_offset();

  data.work_field_cell.fill(0);
  data.ohm.source.fill(0);
  const auto coefficients = hybrid::compute_ohm_coefficients(1.0, 1.0, 1.0, 1.0);
  for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
    for (int iy = data.Lby; iy <= data.Uby; ++iy) {
      for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
        const int  gz     = offset[0] + iz - data.Lbz;
        const int  gy     = offset[1] + iy - data.Lby;
        const int  gx     = offset[2] + ix - data.Lbx;
        const auto center = exact_electric(gz, gy, gx, grid.gdims);
        const auto xm =
            exact_electric(gz, gy, (gx + grid.gdims[2] - 1) % grid.gdims[2], grid.gdims);
        const auto xp = exact_electric(gz, gy, (gx + 1) % grid.gdims[2], grid.gdims);
        const auto ym =
            exact_electric(gz, (gy + grid.gdims[1] - 1) % grid.gdims[1], gx, grid.gdims);
        const auto yp = exact_electric(gz, (gy + 1) % grid.gdims[1], gx, grid.gdims);
        const auto zm =
            exact_electric((gz + grid.gdims[0] - 1) % grid.gdims[0], gy, gx, grid.gdims);
        const auto    zp      = exact_electric((gz + 1) % grid.gdims[0], gy, gx, grid.gdims);
        const float64 density = 2.0 + 0.03 * gx + 0.02 * gy + 0.01 * gz;
        data.ohm.source(iz, iy, ix, 0) = density;
        for (int component = 0; component < 3; ++component) {
          data.ohm.source(iz, iy, ix, component + 1) =
              (density + coefficients.diagonal_minus_2_laplacian) * center[component] -
              coefficients.laplacian_x * (xm[component] + xp[component]) -
              coefficients.laplacian_y * (ym[component] + yp[component]) -
              coefficients.laplacian_z * (zm[component] + zp[component]);
        }
      }
    }
  }

  hybrid_test::OhmTestAccessor accessor;
  accessor.systems.push_back(
      data.ohm.view(data.work_field_cell, {offset[0], offset[1], offset[2]}));
  accessor.exchange = [&]() { exchange_rank4(chunk, data.work_field_cell, hybrid::BoundaryCopy6); };
  accessor.reduce   = [](float64 error_sum, float64 norm_sum) {
    const float64 local[2]  = {error_sum, norm_sum};
    float64       global[2] = {};
    MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return std::pair{global[0], global[1]};
  };
  auto             ohm = hybrid::make_ohm_solver(grid.gdims, coefficients, config);
  elliptic::Solver solver(ohm);
  REQUIRE(solver.solve(accessor) == 0);
  const auto& stats = ohm->get_stats();

  int min_iterations = 0;
  int max_iterations = 0;
  MPI_Allreduce(&stats.iterations, &min_iterations, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&stats.iterations, &max_iterations, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  float64 local_error = 0;
  for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
    for (int iy = data.Lby; iy <= data.Uby; ++iy) {
      for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
        const int  gz       = offset[0] + iz - data.Lbz;
        const int  gy       = offset[1] + iy - data.Lby;
        const int  gx       = offset[2] + ix - data.Lbx;
        const auto expected = exact_electric(gz, gy, gx, grid.gdims);
        for (int component = 0; component < 3; ++component) {
          local_error = std::max(local_error, std::abs(data.work_field_cell(iz, iy, ix, component) -
                                                       expected[component]));
        }
      }
    }
  }
  float64 global_error = 0;
  MPI_Allreduce(&local_error, &global_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

  REQUIRE(stats.converged);
  REQUIRE(stats.relative_residual < 1.0e-10);
  REQUIRE(min_iterations == max_iterations);
  REQUIRE(global_error < 1.0e-9);
}
} // namespace

TEST_CASE("global Ohm solvers solve an asymmetric manufactured MPI system")
{
  SECTION("ssor2")
  {
    solve_manufactured({"ssor2", 500, 1.0e-10});
  }
  for (const auto& preconditioner : {"ssor", "redblack", "jacobi", "none"}) {
    DYNAMIC_SECTION("cg with " << preconditioner)
    {
      solve_manufactured({"cg", 500, 1.0e-10, preconditioner});
    }
  }
}

TEST_CASE("Ohm moment copy halos preserve constant stress derivatives")
{
  const int      mpi_size = get_mpi_size();
  HybridTestGrid grid{{4, 4, 8}, {true, true, true}, {1, 1, mpi_size}, mpi_size};
  auto           context = build_hybrid_exchange_context(grid, false);
  auto&          chunk   = *context.chunk;
  auto           data    = hybrid_test::chunk_data(chunk);

  data.ohm.moment.fill(0);
  for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
    for (int iy = data.Lby; iy <= data.Uby; ++iy) {
      for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
        for (int component = hybrid::moment_component::stress_xx;
             component < hybrid::num_moment_components; ++component) {
          data.ohm.moment(iz, iy, ix, component) = 1.0 + component;
        }
      }
    }
  }
  exchange_rank4(chunk, data.ohm.moment, hybrid::BoundaryCopy10);

  float64 local_derivative = 0;
  for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
    for (int iy = data.Lby; iy <= data.Uby; ++iy) {
      for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
        local_derivative = std::max(
            local_derivative,
            std::abs(data.ohm.moment(iz, iy, ix + 1, hybrid::moment_component::stress_xx) -
                     data.ohm.moment(iz, iy, ix - 1, hybrid::moment_component::stress_xx)));
        local_derivative = std::max(
            local_derivative,
            std::abs(data.ohm.moment(iz, iy + 1, ix, hybrid::moment_component::stress_yy) -
                     data.ohm.moment(iz, iy - 1, ix, hybrid::moment_component::stress_yy)));
        local_derivative = std::max(
            local_derivative,
            std::abs(data.ohm.moment(iz + 1, iy, ix, hybrid::moment_component::stress_zz) -
                     data.ohm.moment(iz - 1, iy, ix, hybrid::moment_component::stress_zz)));
      }
    }
  }
  float64 global_derivative = 0;
  MPI_Allreduce(&local_derivative, &global_derivative, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  REQUIRE(global_derivative == 0.0);
}
