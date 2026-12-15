// -*- C++ -*-
#include "ohm/hybrid_ohm_factory.hpp"
#include "ohm/hybrid_ohm_ssor2.hpp"
#include "test_hybrid_ohm_accessor.hpp"

#include "elliptic/elliptic.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <memory>
#include <stdexcept>

namespace
{
void fill_boundary(nix::Array4D<float64>& field, int Lbx, int Ubx, int Lby, int Uby, int Lbz,
                   int Ubz, float64 ex, float64 ey, float64 ez)
{
  for (int iz = Lbz - 1; iz <= Ubz + 1; ++iz) {
    for (int iy = Lby - 1; iy <= Uby + 1; ++iy) {
      field(iz, iy, Lbx - 1, 0) = ex;
      field(iz, iy, Ubx + 1, 0) = ex;
      field(iz, iy, Lbx - 1, 1) = ey;
      field(iz, iy, Ubx + 1, 1) = ey;
      field(iz, iy, Lbx - 1, 2) = ez;
      field(iz, iy, Ubx + 1, 2) = ez;
    }
  }
  for (int iz = Lbz - 1; iz <= Ubz + 1; ++iz) {
    for (int ix = Lbx - 1; ix <= Ubx + 1; ++ix) {
      field(iz, Lby - 1, ix, 0) = ex;
      field(iz, Uby + 1, ix, 0) = ex;
      field(iz, Lby - 1, ix, 1) = ey;
      field(iz, Uby + 1, ix, 1) = ey;
      field(iz, Lby - 1, ix, 2) = ez;
      field(iz, Uby + 1, ix, 2) = ez;
    }
  }
  for (int iy = Lby - 1; iy <= Uby + 1; ++iy) {
    for (int ix = Lbx - 1; ix <= Ubx + 1; ++ix) {
      field(Lbz - 1, iy, ix, 0) = ex;
      field(Ubz + 1, iy, ix, 0) = ex;
      field(Lbz - 1, iy, ix, 1) = ey;
      field(Ubz + 1, iy, ix, 1) = ey;
      field(Lbz - 1, iy, ix, 2) = ez;
      field(Ubz + 1, iy, ix, 2) = ez;
    }
  }
}

nix::Array4D<float64> make_constant_source(int nz, int ny, int nx, float64 coeff, float64 vx,
                                           float64 vy, float64 vz)
{
  nix::Array4D<float64> src = xt::zeros<float64>({nz, ny, nx, 4});
  for (int iz = 0; iz < nz; ++iz) {
    for (int iy = 0; iy < ny; ++iy) {
      for (int ix = 0; ix < nx; ++ix) {
        src(iz, iy, ix, 0) = coeff;
        src(iz, iy, ix, 1) = vx * coeff;
        src(iz, iy, ix, 2) = vy * coeff;
        src(iz, iy, ix, 3) = vz * coeff;
      }
    }
  }
  return src;
}

/// SSOR2 behind elliptic::Solver, for a grid of dims cells
std::shared_ptr<hybrid::HybridOhm> make_ssor2(Dims3D dims, int max_iterations, float64 tolerance)
{
  const auto coeff = hybrid::compute_ohm_coefficients(20.0, 0.5, 2.0, 4.0);
  return hybrid::make_ohm_solver(dims, coeff, {"ssor2", max_iterations, tolerance});
}
} // namespace

TEST_CASE("SSOR2 solver converges on manufactured constant solution")
{
  constexpr int interior_nz = 4;
  constexpr int interior_ny = 4;
  constexpr int interior_nx = 4;
  constexpr int total_nz    = interior_nz + 2;
  constexpr int total_ny    = interior_ny + 2;
  constexpr int total_nx    = interior_nx + 2;

  nix::Array4D<float64> field = xt::zeros<float64>({total_nz, total_ny, total_nx, 6});
  nix::Array4D<float64> source =
      make_constant_source(total_nz, total_ny, total_nx, 1.5, 2.0, -3.0, 1.0);
  fill_boundary(field, 1, interior_nx, 1, interior_ny, 1, interior_nz, 2.0, -3.0, 1.0);

  hybrid_test::OhmTestAccessor accessor;
  accessor.systems.push_back(
      {field, source, 1, interior_nx, 1, interior_ny, 1, interior_nz, {0, 0, 0}});
  auto             ohm = make_ssor2({interior_nz, interior_ny, interior_nx}, 100, 1.0e-5);
  elliptic::Solver solver(ohm);

  REQUIRE(solver.solve(accessor) == 0);
  REQUIRE(ohm->get_stats().converged);
  for (int iz = 1; iz <= interior_nz; ++iz) {
    for (int iy = 1; iy <= interior_ny; ++iy) {
      for (int ix = 1; ix <= interior_nx; ++ix) {
        REQUIRE(field(iz, iy, ix, 0) == Catch::Approx(2.0).margin(5.0e-8));
        REQUIRE(field(iz, iy, ix, 1) == Catch::Approx(-3.0).margin(5.0e-8));
        REQUIRE(field(iz, iy, ix, 2) == Catch::Approx(1.0).margin(5.0e-8));
      }
    }
  }
}

TEST_CASE("SSOR2 solver converges to zero on constant source with zero boundary")
{
  constexpr int interior_nz = 4;
  constexpr int interior_ny = 4;
  constexpr int interior_nx = 4;
  constexpr int total_nz    = interior_nz + 2;
  constexpr int total_ny    = interior_ny + 2;
  constexpr int total_nx    = interior_nx + 2;

  nix::Array4D<float64>        field  = xt::zeros<float64>({total_nz, total_ny, total_nx, 6});
  nix::Array4D<float64>        source = xt::ones<float64>({total_nz, total_ny, total_nx, 4});
  hybrid_test::OhmTestAccessor accessor;
  accessor.systems.push_back(
      {field, source, 1, interior_nx, 1, interior_ny, 1, interior_nz, {0, 0, 0}});
  auto             ohm = make_ssor2({interior_nz, interior_ny, interior_nx}, 200, 1.0e-5);
  elliptic::Solver solver(ohm);

  REQUIRE(solver.solve(accessor) == 0);
  REQUIRE(ohm->get_stats().converged);
}

TEST_CASE("Legacy SSOR2 applies one globally synchronized iteration sequence")
{
  nix::Array4D<float64>        field                = xt::zeros<float64>({3, 3, 3, 6});
  nix::Array4D<float64>        source               = xt::ones<float64>({3, 3, 3, 4});
  int                          exchanges            = 0;
  int                          reductions           = 0;
  int                          recorded_iterations  = 0;
  bool                         recorded_convergence = false;
  hybrid_test::OhmTestAccessor accessor;
  accessor.systems.push_back({field, source, 1, 1, 1, 1, 1, 1, {0, 0, 0}});
  accessor.exchange = [&]() { ++exchanges; };
  accessor.reduce   = [&](float64, float64) {
    ++reductions;
    return reductions == 1 ? std::pair<float64, float64>{1.0, 1.0}
                             : std::pair<float64, float64>{1.0e-12, 1.0};
  };
  auto ohm = make_ssor2({1, 1, 1}, 10, 1.0e-5);
  ohm->set_monitor([&](int iteration, const hybrid::OhmSolveStats& stats) {
    recorded_iterations  = iteration;
    recorded_convergence = stats.converged;
  });
  elliptic::Solver solver(ohm);

  REQUIRE(solver.solve(accessor) == 0);

  const auto& stats = ohm->get_stats();
  REQUIRE(stats.converged);
  REQUIRE(stats.iterations == 2);
  REQUIRE(stats.residual_norm == Catch::Approx(1.0e-6));
  REQUIRE(stats.source_norm == Catch::Approx(1.0));
  REQUIRE(stats.relative_residual == Catch::Approx(1.0e-6));
  REQUIRE(exchanges == 4);
  REQUIRE(reductions == 2);
  REQUIRE(recorded_iterations == 2);
  REQUIRE(recorded_convergence);
}

TEST_CASE("Legacy SSOR2 reports iteration exhaustion as failure")
{
  nix::Array4D<float64>        field  = xt::zeros<float64>({3, 3, 3, 6});
  nix::Array4D<float64>        source = xt::ones<float64>({3, 3, 3, 4});
  hybrid_test::OhmTestAccessor accessor;
  accessor.systems.push_back({field, source, 1, 1, 1, 1, 1, 1, {0, 0, 0}});
  accessor.reduce      = [](float64, float64) { return std::pair<float64, float64>{1.0, 1.0}; };
  auto             ohm = make_ssor2({1, 1, 1}, 2, 1.0e-5);
  elliptic::Solver solver(ohm);

  // the last iterate is kept: the solve succeeds, but has not converged
  REQUIRE(solver.solve(accessor) == 0);
  REQUIRE_FALSE(ohm->get_stats().converged);
  REQUIRE(ohm->get_stats().iterations == 2);
}

TEST_CASE("Ohm solver factory rejects an unknown backend")
{
  const auto coeff = hybrid::compute_ohm_coefficients(20.0, 0.5, 2.0, 4.0);
  REQUIRE(std::dynamic_pointer_cast<hybrid::HybridOhmSsor2>(
              hybrid::make_ohm_solver({1, 1, 4}, coeff, {"ssor2", 10, 1.0e-5})) != nullptr);
  REQUIRE_THROWS_AS(hybrid::make_ohm_solver({1, 1, 4}, coeff, {"sor", 10, 1.0e-5}),
                    std::invalid_argument);
}

TEST_CASE("Ohm accessor packs and unpacks one component in global order")
{
  // two chunks of 1 x 2 x 3 cells side by side along x (offsets 0 and 3), one ghost cell
  nix::Array4D<float64> field0  = xt::zeros<float64>({3, 4, 5, 6});
  nix::Array4D<float64> field1  = xt::zeros<float64>({3, 4, 5, 6});
  nix::Array4D<float64> source0 = xt::zeros<float64>({3, 4, 5, 4});
  nix::Array4D<float64> source1 = xt::zeros<float64>({3, 4, 5, 4});
  for (int iy = 1; iy <= 2; ++iy) {
    for (int ix = 1; ix <= 3; ++ix) {
      for (int c = 0; c < 4; ++c) {
        source0(1, iy, ix, c) = 100 * c + 10 * iy + ix;
        source1(1, iy, ix, c) = 1000 + 100 * c + 10 * iy + ix;
      }
    }
  }
  hybrid_test::OhmTestAccessor accessor;
  accessor.systems.push_back({field0, source0, 1, 3, 1, 2, 1, 1, {0, 0, 0}});
  accessor.systems.push_back({field1, source1, 1, 3, 1, 2, 1, 1, {0, 0, 3}});

  REQUIRE(accessor.get_num_chunks() == 2);
  REQUIRE(accessor.get_num_grids_per_chunk() == 6);
  REQUIRE(accessor.get_num_grids_total() == 12);

  // global index on the 1 x 2 x 6 grid: chunk-major, then y, x within a chunk
  std::vector<int> index(12);
  accessor.build_global_index(index, {1, 2, 6});
  REQUIRE(index == std::vector<int>{0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11});

  // right-hand side of the y component (source component 2)
  std::vector<float64> buffer(12);
  accessor.select_component(1);
  REQUIRE(accessor.pack(buffer.data(), 12) == 12);
  REQUIRE(buffer[0] == 211);
  REQUIRE(buffer[5] == 223);
  REQUIRE(buffer[6] == 1211);
  REQUIRE(buffer[11] == 1223);

  // into the y component of the electric field
  for (int i = 0; i < 12; ++i) {
    buffer[i] = i;
  }
  REQUIRE(accessor.unpack(buffer.data(), 12) == 12);
  REQUIRE(field0(1, 1, 1, 1) == 0);
  REQUIRE(field0(1, 2, 3, 1) == 5);
  REQUIRE(field1(1, 1, 1, 1) == 6);
  REQUIRE(field1(1, 2, 3, 1) == 11);
  REQUIRE(field0(1, 1, 1, 0) == 0);
  REQUIRE(field0(0, 0, 0, 1) == 0);
}
