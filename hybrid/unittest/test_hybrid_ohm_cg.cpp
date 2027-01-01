// -*- C++ -*-
#include "ohm/hybrid_ohm_cg.hpp"
#include "ohm/hybrid_ohm_factory.hpp"
#include "test_hybrid_ohm_accessor.hpp"

#include "elliptic/elliptic.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
///
/// a periodic Ohm's law system on one chunk of nz x ny x nx cells (one ghost cell) with a
/// manufactured solution, a variable charge moment and unequal spacings
///
struct PeriodicSystem {
  int                     nz;
  int                     ny;
  int                     nx;
  hybrid::OhmCoefficients coeff;
  nix::Array4D<float64>   field;
  nix::Array4D<float64>   source;
  nix::Array4D<float64>   exact;
  bool                    poison = false; ///< set the ghost cells not to be read to NaN

  PeriodicSystem(int nz, int ny, int nx, float64 light_speed)
      : nz(nz), ny(ny), nx(nx),
        coeff(hybrid::compute_ohm_coefficients(light_speed, 0.25, 0.5, 1.0, nx > 1, ny > 1, nz > 1))
  {
    const size_t shape[4] = {static_cast<size_t>(nz + 2), static_cast<size_t>(ny + 2),
                             static_cast<size_t>(nx + 2), 6};
    field                 = xt::zeros<float64>({shape[0], shape[1], shape[2], shape[3]});
    exact                 = xt::zeros<float64>({shape[0], shape[1], shape[2], size_t(3)});
    source                = xt::zeros<float64>({shape[0], shape[1], shape[2], size_t(4)});

    const float64 pi = nix::math::pi;
    for (int iz = 1; iz <= nz; ++iz) {
      for (int iy = 1; iy <= ny; ++iy) {
        for (int ix = 1; ix <= nx; ++ix) {
          const float64 x       = 2 * pi * (ix - 1) / nx;
          const float64 y       = 2 * pi * (iy - 1) / ny;
          const float64 z       = 2 * pi * (iz - 1) / nz;
          exact(iz, iy, ix, 0)  = 0.7 + 0.2 * std::sin(x) + 0.1 * std::cos(y);
          exact(iz, iy, ix, 1)  = -0.4 + 0.15 * std::cos(x + z) - 0.05 * std::sin(y);
          exact(iz, iy, ix, 2)  = 0.2 + 0.12 * std::sin(x - y) + 0.08 * std::cos(z);
          source(iz, iy, ix, 0) = 1.0 + 0.5 * std::sin(x + 2 * y) + 0.25 * std::cos(z);
        }
      }
    }
    fill_periodic(exact);
    for (int iz = 1; iz <= nz; ++iz) {
      for (int iy = 1; iy <= ny; ++iy) {
        for (int ix = 1; ix <= nx; ++ix) {
          const float64 d = source(iz, iy, ix, 0) + coeff.diagonal_minus_2_laplacian;
          for (int c = 0; c < 3; ++c) {
            source(iz, iy, ix, c + 1) =
                d * exact(iz, iy, ix, c) -
                coeff.laplacian_x * (exact(iz, iy, ix - 1, c) + exact(iz, iy, ix + 1, c)) -
                coeff.laplacian_y * (exact(iz, iy - 1, ix, c) + exact(iz, iy + 1, ix, c)) -
                coeff.laplacian_z * (exact(iz - 1, iy, ix, c) + exact(iz + 1, iy, ix, c));
          }
        }
      }
    }
  }

  /// periodic ghost cells of an array
  void fill_periodic(nix::Array4D<float64>& a) const
  {
    const auto wrap = [](int i, int n) { return (i - 1 + n) % n + 1; };
    for (int iz = 0; iz <= nz + 1; ++iz) {
      for (int iy = 0; iy <= ny + 1; ++iy) {
        for (int ix = 0; ix <= nx + 1; ++ix) {
          const int jz = wrap(iz, nz);
          const int jy = wrap(iy, ny);
          const int jx = wrap(ix, nx);
          if (jz != iz || jy != iy || jx != ix) {
            for (size_t c = 0; c < a.shape(3); ++c) {
              a(iz, iy, ix, c) = a(jz, jy, jx, c);
            }
          }
        }
      }
    }
  }

  hybrid_test::OhmTestAccessor accessor()
  {
    hybrid_test::OhmTestAccessor result;
    result.systems.push_back({field, source, 1, nx, 1, ny, 1, nz, {0, 0, 0}});
    result.exchange = [this]() {
      fill_periodic(field);
      if (poison) {
        poison_unused(field);
      }
    };
    return result;
  }

  /// set the ghost cells that a solver must not read to NaN: the edges, the corners, and those
  /// along a dimension without extent
  void poison_unused(nix::Array4D<float64>& a) const
  {
    for (int iz = 0; iz <= nz + 1; ++iz) {
      for (int iy = 0; iy <= ny + 1; ++iy) {
        for (int ix = 0; ix <= nx + 1; ++ix) {
          const bool ghost_z = iz == 0 || iz == nz + 1;
          const bool ghost_y = iy == 0 || iy == ny + 1;
          const bool ghost_x = ix == 0 || ix == nx + 1;
          if (ghost_z + ghost_y + ghost_x > 1 || (ghost_z && nz == 1) || (ghost_y && ny == 1) ||
              (ghost_x && nx == 1)) {
            for (size_t c = 0; c < a.shape(3); ++c) {
              a(iz, iy, ix, c) = std::numeric_limits<float64>::quiet_NaN();
            }
          }
        }
      }
    }
  }

  /// largest error of the electric field against the manufactured solution
  float64 error() const
  {
    float64 result = 0;
    for (int iz = 1; iz <= nz; ++iz) {
      for (int iy = 1; iy <= ny; ++iy) {
        for (int ix = 1; ix <= nx; ++ix) {
          for (int c = 0; c < 3; ++c) {
            result = std::max(result, std::abs(field(iz, iy, ix, c) - exact(iz, iy, ix, c)));
          }
        }
      }
    }
    return result;
  }

  /// solve with config, returning the statistics
  hybrid::OhmSolveStats solve(const hybrid::OhmSolverConfig& config)
  {
    auto             acc = accessor();
    auto             ohm = hybrid::make_ohm_solver({nz, ny, nx}, coeff, config);
    elliptic::Solver solver(ohm);
    REQUIRE(solver.solve(acc) == 0);
    return ohm->get_stats();
  }
};

///
/// The system of PeriodicSystem between two boundaries in x: the ghost cells mirror the x component
/// and average the others to a prescribed value on the boundary, as at a wall or an inflow
///
struct BoundedSystem : PeriodicSystem {
  static constexpr float64 boundary_value[3] = {0.0, 0.3, -0.2};

  struct Accessor : hybrid_test::OhmTestAccessor {
    std::function<void()> set_boundary;

    bool has_boundary(int) const override
    {
      return true;
    }

    void set_boundary_electric(int) override
    {
      set_boundary();
    }
  };

  BoundedSystem(int ny, int nx, float64 light_speed) : PeriodicSystem(1, ny, nx, light_speed)
  {
    fill_boundary(exact);
    for (int iy = 1; iy <= ny; ++iy) {
      for (int ix = 1; ix <= nx; ++ix) {
        const float64 d = source(1, iy, ix, 0) + coeff.diagonal_minus_2_laplacian;
        for (int c = 0; c < 3; ++c) {
          source(1, iy, ix, c + 1) =
              d * exact(1, iy, ix, c) -
              coeff.laplacian_x * (exact(1, iy, ix - 1, c) + exact(1, iy, ix + 1, c)) -
              coeff.laplacian_y * (exact(1, iy - 1, ix, c) + exact(1, iy + 1, ix, c));
        }
      }
    }
  }

  /// ghost cells of an array beyond the boundaries in x
  void fill_boundary(nix::Array4D<float64>& a) const
  {
    for (int iz = 0; iz <= nz + 1; ++iz) {
      for (int iy = 0; iy <= ny + 1; ++iy) {
        a(iz, iy, 0, 0)      = a(iz, iy, 1, 0);
        a(iz, iy, nx + 1, 0) = a(iz, iy, nx, 0);
        for (int c = 1; c < 3; ++c) {
          a(iz, iy, 0, c)      = 2 * boundary_value[c] - a(iz, iy, 1, c);
          a(iz, iy, nx + 1, c) = 2 * boundary_value[c] - a(iz, iy, nx, c);
        }
      }
    }
  }

  hybrid::OhmSolveStats solve(const hybrid::OhmSolverConfig& config)
  {
    Accessor acc;
    acc.systems.push_back({field, source, 1, nx, 1, ny, 1, nz, {0, 0, 0}});
    acc.set_boundary = [this]() { fill_boundary(field); };
    acc.exchange     = [this]() {
      fill_periodic(field);
      fill_boundary(field);
    };
    auto             ohm = hybrid::make_ohm_solver({nz, ny, nx}, coeff, config);
    elliptic::Solver solver(ohm);
    REQUIRE(solver.solve(acc) == 0);
    return ohm->get_stats();
  }
};
} // namespace

TEST_CASE("CG solves a system between two boundaries with every preconditioner")
{
  for (const auto& preconditioner : hybrid::HybridOhmCg::preconditioner_names()) {
    DYNAMIC_SECTION(preconditioner)
    {
      BoundedSystem system(6, 8, 1.0);
      const auto    stats = system.solve({"cg", 100, 1.0e-12, preconditioner});
      REQUIRE(stats.converged);
      REQUIRE(system.error() < 1.0e-10);
    }
  }
}

TEST_CASE("CG solves manufactured periodic systems with every preconditioner")
{
  for (const auto& preconditioner : hybrid::HybridOhmCg::preconditioner_names()) {
    DYNAMIC_SECTION("3D with " << preconditioner)
    {
      PeriodicSystem system(4, 6, 8, 1.0);
      const auto     stats = system.solve({"cg", 500, 1.0e-12, preconditioner});
      REQUIRE(stats.converged);
      REQUIRE(stats.relative_residual < 1.0e-12);
      REQUIRE(system.error() < 1.0e-10);
    }
    DYNAMIC_SECTION("2D with " << preconditioner)
    {
      PeriodicSystem system(1, 6, 8, 1.0);
      REQUIRE(system.coeff.laplacian_z == 0.0);
      const auto stats = system.solve({"cg", 500, 1.0e-12, preconditioner});
      REQUIRE(stats.converged);
      REQUIRE(system.error() < 1.0e-10);
    }
  }
}

TEST_CASE("CG and GS read only the ghost cells at the faces along dimensions with extent")
{
  std::vector<hybrid::OhmSolverConfig> configs = {{"gs", 500, 1.0e-12}};
  for (const auto& preconditioner : hybrid::HybridOhmCg::preconditioner_names()) {
    configs.push_back({"cg", 500, 1.0e-12, preconditioner});
  }
  const std::vector<Dims3D> grids = {{1, 1, 8}, {1, 6, 1}, {1, 6, 8}, {4, 1, 8}, {4, 6, 8}};

  for (const auto& config : configs) {
    for (const auto& dims : grids) {
      DYNAMIC_SECTION(config.name << " " << config.preconditioner << " " << dims[0] << "x"
                                  << dims[1] << "x" << dims[2])
      {
        PeriodicSystem expected(dims[0], dims[1], dims[2], 1.0);
        PeriodicSystem system(dims[0], dims[1], dims[2], 1.0);
        system.poison = true;
        system.poison_unused(system.field);

        const auto expected_stats = expected.solve(config);
        const auto stats          = system.solve(config);
        REQUIRE(stats.converged);
        REQUIRE(stats.iterations == expected_stats.iterations);
        REQUIRE(system.error() < 1.0e-10);
        REQUIRE(system.error() == expected.error());
      }
    }
  }
}

TEST_CASE("CG and GS agree on a manufactured periodic system")
{
  PeriodicSystem gs(4, 6, 8, 1.0);
  PeriodicSystem cg(4, 6, 8, 1.0);
  REQUIRE(gs.solve({"gs", 1000, 1.0e-12}).converged);
  REQUIRE(cg.solve({"cg", 1000, 1.0e-12, "block_gs"}).converged);
  float64 difference = 0;
  for (int iz = 1; iz <= 4; ++iz) {
    for (int iy = 1; iy <= 6; ++iy) {
      for (int ix = 1; ix <= 8; ++ix) {
        for (int c = 0; c < 3; ++c) {
          difference =
              std::max(difference, std::abs(gs.field(iz, iy, ix, c) - cg.field(iz, iy, ix, c)));
        }
      }
    }
  }
  REQUIRE(difference < 1.0e-10);
}

TEST_CASE("CG preconditioners reduce the iterations of a stiff system")
{
  // (d_e / dx)^2 = 100 along x
  const hybrid::OhmSolverConfig none     = {"cg", 2000, 1.0e-10, "none"};
  const hybrid::OhmSolverConfig block_gs = {"cg", 2000, 1.0e-10, "block_gs"};
  const hybrid::OhmSolverConfig gs       = {"cg", 2000, 1.0e-10, "gs"};
  PeriodicSystem                a(1, 16, 32, 2.5);
  PeriodicSystem                b(1, 16, 32, 2.5);
  PeriodicSystem                c(1, 16, 32, 2.5);
  const auto                    plain  = a.solve(none);
  const auto                    block  = b.solve(block_gs);
  const auto                    colors = c.solve(gs);
  REQUIRE(plain.converged);
  REQUIRE(block.converged);
  REQUIRE(colors.converged);
  REQUIRE(block.iterations < plain.iterations);
  REQUIRE(colors.iterations < plain.iterations);
}

TEST_CASE("CG keeps an exact initial guess")
{
  PeriodicSystem system(4, 6, 8, 1.0);
  system.field = xt::zeros<float64>(system.field.shape());
  for (int iz = 0; iz <= 5; ++iz) {
    for (int iy = 0; iy <= 7; ++iy) {
      for (int ix = 0; ix <= 9; ++ix) {
        for (int c = 0; c < 3; ++c) {
          system.field(iz, iy, ix, c) = system.exact(iz, iy, ix, c);
        }
      }
    }
  }
  const auto stats = system.solve({"cg", 10, 1.0e-10, "block_gs"});
  REQUIRE(stats.converged);
  REQUIRE(stats.iterations == 0);
  REQUIRE(system.error() == 0.0);
}

TEST_CASE("CG rejects invalid preconditioners")
{
  const auto coeff = hybrid::compute_ohm_coefficients(1.0, 1.0, 1.0, 1.0, true, true, false);
  REQUIRE_THROWS_AS(hybrid::make_ohm_solver({1, 4, 4}, coeff, {"cg", 10, 1.0e-5, "ilu"}),
                    std::invalid_argument);
  // "gs" (red-black ordering) needs an even number of cells along every direction in use
  REQUIRE_THROWS_AS(hybrid::make_ohm_solver({1, 5, 4}, coeff, {"cg", 10, 1.0e-5, "gs"}),
                    std::invalid_argument);
  REQUIRE_NOTHROW(hybrid::make_ohm_solver({1, 4, 4}, coeff, {"cg", 10, 1.0e-5, "gs"}));
}
