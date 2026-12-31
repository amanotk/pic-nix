// -*- C++ -*-
#include "ohm/hybrid_ohm_factory.hpp"
#include "test_hybrid_context.hpp"
#include "test_hybrid_data.hpp"
#include "test_hybrid_ohm_accessor.hpp"

#include "elliptic/elliptic.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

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
  accessor.reduce   = [](float64* values, int count) {
    MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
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
  SECTION("gs")
  {
    solve_manufactured({"gs", 500, 1.0e-10});
  }
  for (const auto& preconditioner : {"jacobi", "gs", "block_gs", "none"}) {
    DYNAMIC_SECTION("cg with " << preconditioner)
    {
      solve_manufactured({"cg", 500, 1.0e-10, preconditioner});
    }
  }
#if PICNIX_ENABLE_PETSC
  SECTION("petsc")
  {
    solve_manufactured({"petsc", 500, 1.0e-10});
  }
#endif
}

TEST_CASE("the halo of the Ohm solver holds the electric field in one layer at the faces")
{
  const int size  = get_mpi_size();
  const int order = GENERATE(2, 4); // two and three ghost cells
  const int dim   = GENERATE(1, 2, 3);

  // chunks of 4 cells or more along every dimension with extent
  HybridTestGrid grid;
  if (dim == 1) {
    grid = {{1, 1, 4 * size}, {false, false, true}, {1, 1, size}, size};
  } else if (dim == 2) {
    grid = {{1, 10, 2 * size}, {false, true, true}, {1, 2, size / 2}, size};
  } else {
    const int ny = size > 2 ? 2 : 1;
    const int nx = size > 4 ? 2 : 1;
    grid         = {{8, 5 * ny, 6 * nx}, {true, true, true}, {2, ny, nx}, size};
  }

  // serialized once, so that the buffers of a chunk that has moved are tested as well
  auto       context = build_hybrid_exchange_context(grid, true, order);
  auto&      chunk   = *context.chunk;
  auto       data    = hybrid_test::chunk_data(chunk);
  auto&      array   = data.work_field_cell;
  const auto offset  = chunk.get_offset();
  const auto dims    = chunk.get_dims();
  const int  nb      = chunk.get_boundary_margin();
  REQUIRE(nb == (order == 2 ? 2 : 3));

  // the value of a cell from its global index, across the periodic boundary
  const auto value = [&](int iz, int iy, int ix, int c) {
    const int local[3] = {iz, iy, ix};
    float64   result   = c + 1;
    for (int d = 0; d < 3; ++d) {
      const int n = grid.gdims[d];
      result      = 100 * result + (offset[d] + local[d] - nb + n) % n;
    }
    return result;
  };
  const auto number_of_ghosts = [&](int iz, int iy, int ix) {
    const int local[3] = {iz, iy, ix};
    int       number   = 0;
    for (int d = 0; d < 3; ++d) {
      number += local[d] < nb || local[d] >= nb + dims[d];
    }
    return number;
  };
  // only the layer next to a face along a dimension with extent
  const auto is_face = [&](int iz, int iy, int ix) {
    const int local[3] = {iz, iy, ix};
    bool      adjacent = false;
    for (int d = 0; d < 3; ++d) {
      adjacent = adjacent || (grid.has_dim[d] && (local[d] == nb - 1 || local[d] == nb + dims[d]));
    }
    return adjacent && number_of_ghosts(iz, iy, ix) == 1;
  };
  const auto for_each = [&](auto&& operation) {
    for (int iz = 0; iz < static_cast<int>(array.shape()[0]); ++iz) {
      for (int iy = 0; iy < static_cast<int>(array.shape()[1]); ++iy) {
        for (int ix = 0; ix < static_cast<int>(array.shape()[2]); ++ix) {
          for (int c = 0; c < hybrid::num_field_components; ++c) {
            operation(iz, iy, ix, c);
          }
        }
      }
    }
  };

  constexpr float64 untouched = -1;
  for_each([&](int iz, int iy, int ix, int c) {
    array(iz, iy, ix, c) = number_of_ghosts(iz, iy, ix) == 0 ? value(iz, iy, ix, c) : untouched;
  });
  exchange_rank4(chunk, array, hybrid::BoundaryFace3);

  int errors = 0;
  for_each([&](int iz, int iy, int ix, int c) {
    const bool filled = number_of_ghosts(iz, iy, ix) == 0 ||
                        (is_face(iz, iy, ix) && c < hybrid::num_vector_components);
    errors += array(iz, iy, ix, c) != (filled ? value(iz, iy, ix, c) : untouched);
  });
  REQUIRE(errors == 0);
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
