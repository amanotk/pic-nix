// -*- C++ -*-
#include "engine/moment.hpp"
#include "engine/particle.hpp"
#include "hybrid_chunk.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
constexpr float64 time_step   = 0.1;
constexpr float64 light_speed = 10.0;

/// a chunk with random sorted particles, 0 to 59 in each cell, which move by up to speed cells in a
/// step, and a random field; enough for several batches of any SIMD width in the smallest grid
struct Problem {
  hybrid::HybridChunk   chunk;
  nix::Array4D<float64> field;

  Problem(Bool3D has_dim, float64 speed, int order = 2) : chunk(make_dims(has_dim), has_dim)
  {
    const auto   dims      = make_dims(has_dim);
    const int    offset[3] = {0, 0, 0};
    const int    global[3] = {dims[0], dims[1], dims[2]};
    nix::json    config    = {{"Ns", 1},        {"cc", light_speed},
                              {"delh", 0.5},    {"gamma", 5.0 / 3.0},
                              {"order", order}, {"option", nix::json::object()}};
    std::mt19937 engine(1234);
    chunk.set_global_context(offset, global);
    chunk.setup(config);

    std::uniform_real_distribution<float64> uniform(0.0, 1.0);
    std::uniform_int_distribution<int>      number(0, 59);
    std::vector<std::array<float64, 6>>     list;
    for (int iz = 0; iz < dims[0]; ++iz) {
      for (int iy = 0; iy < dims[1]; ++iy) {
        for (int ix = 0; ix < dims[2]; ++ix) {
          for (int n = number(engine); n > 0; --n) {
            std::array<float64, 6> p = {0.5 * (ix + uniform(engine)), 0.5 * (iy + uniform(engine)),
                                        0.5 * (iz + uniform(engine))};
            for (int c = 3; c < 6; ++c) {
              p[c] = (2 * uniform(engine) - 1) * speed * 0.5 / time_step;
            }
            list.push_back(p);
          }
        }
      }
    }
    auto& p = particle();
    p.q     = 1.5;
    p.m     = 0.5;
    p.resize(static_cast<int>(list.size()));
    p.Np = static_cast<int>(list.size());
    for (int ip = 0; ip < p.Np; ++ip) {
      std::copy(list[ip].begin(), list[ip].end(), &p.xu(ip, 0));
      p.xu(ip, 6) = ip;
    }
    sort();

    field.resize(chunk.state().field_cell.shape());
    for (auto& value : field) {
      value = 0.2 * (2 * uniform(engine) - 1);
    }
  }

  static Dims3D make_dims(Bool3D has_dim)
  {
    return {has_dim[0] ? 4 : 1, has_dim[1] ? 5 : 1, has_dim[2] ? 6 : 1};
  }

  nix::XtensorParticle& particle()
  {
    return *chunk.state().particles[0];
  }

  void sort()
  {
    particle().count(0, particle().Np - 1, true, chunk.get_order());
    particle().sort();
  }

  std::vector<float64> values()
  {
    auto& p = particle();
    return {p.xu.data(), p.xu.data() + p.Np * nix::Particle::Nc};
  }

  /// fraction of the particles that are not in the cell in which they were sorted
  float64 count_crossed()
  {
    auto p      = particle();
    int  number = 0;
    int  ip     = 0;
    p.count(0, p.Np - 1, true, chunk.get_order());
    for (int index = 0; index < p.Ng; ++index) {
      for (; ip < particle().pindex(index + 1); ++ip) {
        number += p.gindex(ip) != index;
      }
    }
    return static_cast<float64>(number) / p.Np;
  }
};

template <typename Array>
float64 max_difference(const Array& a, const Array& b)
{
  REQUIRE(a.size() == b.size());
  float64 difference = 0;
  float64 largest    = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    REQUIRE(std::isfinite(a.data()[i]));
    REQUIRE(std::isfinite(b.data()[i]));
    difference = std::max(difference, std::abs(a.data()[i] - b.data()[i]));
    largest    = std::max(largest, std::abs(b.data()[i]));
  }
  REQUIRE(largest > 0);
  return difference / largest;
}

/// the push and the deposit of one particle after the other
template <int Order, bool HasZ, bool HasY, bool HasX>
void push_and_deposit(Problem& problem)
{
  auto&         p      = problem.particle();
  auto&         moment = problem.chunk.state().moment_kinetic;
  const float64 qe     = 0.5 * time_step * p.q / p.m;
  const float64 qb     = qe / light_speed;
  moment.fill(0);
  for (int ip = 0; ip < p.Np; ++ip) {
    float64* x = &p.xu(ip, 0);
    float64  eb[hybrid::num_field_components];
    for (int c = 0; c < 3; ++c) {
      x[c] += 0.5 * time_step * x[c + 3];
    }
    hybrid::engine::interpolate_field(
        problem.field, hybrid::engine::ParticleShape<Order, HasZ, HasY, HasX>(p, x), eb);
    nix::primitives::push_boris_nonrelativistic(x[3], x[4], x[5], eb[0] * qe, eb[1] * qe,
                                                eb[2] * qe, eb[3] * qb, eb[4] * qb, eb[5] * qb);
    for (int c = 0; c < 3; ++c) {
      x[c] += 0.5 * time_step * x[c + 3];
    }
    hybrid::engine::deposit_particle<Order, HasZ, HasY, HasX>(p, x, moment.data(),
                                                              moment.strides());
  }
}

void compare_kernels(Problem& sorted, Problem& scalar)
{
  REQUIRE(sorted.particle().Np > 5 * hybrid::engine::particle_batch_size);
  hybrid::engine::push_particles(sorted.chunk.state().particles, sorted.field, time_step,
                                 light_speed, sorted.chunk.get_order());
  auto& p = scalar.particle();
  hybrid::engine::dispatch_shape(
      scalar.chunk.get_order(), p.has_zdim, p.has_ydim, p.has_xdim,
      [&](auto n, auto z, auto y, auto x) { push_and_deposit<n(), z(), y(), x()>(scalar); });
  const auto a = sorted.values();
  const auto b = scalar.values();
  REQUIRE(max_difference(a, b) < 1.0e-14);
  for (size_t i = 6; i < a.size(); i += nix::Particle::Nc) {
    REQUIRE(a[i] == b[i]);
  }

  auto moment = sorted.chunk.state().moment_kinetic;
  hybrid::engine::deposit_moments(sorted.chunk.state().particles, moment, sorted.chunk.get_order());
  REQUIRE(max_difference(moment, scalar.chunk.state().moment_kinetic) < 1.0e-13);
}
} // namespace

TEST_CASE("particle kernels agree with a loop over single particles")
{
  const auto has_dim =
      GENERATE(Bool3D{false, false, true}, Bool3D{false, true, false}, Bool3D{true, false, false},
               Bool3D{false, true, true}, Bool3D{true, false, true}, Bool3D{true, true, true});
  const float64 speed = GENERATE(0.1, 0.3, 0.8);
  const int     order = GENERATE(1, 2, 3, 4);
  Problem       sorted(has_dim, speed, order);
  Problem       scalar(has_dim, speed, order);
  compare_kernels(sorted, scalar);

  // both the particles inside and outside of their cells have been there; the slowest of a small
  // grid may all have stayed
  const float64 crossed = sorted.count_crossed();
  REQUIRE((crossed > 0 || speed < 0.2));
  REQUIRE(crossed < 1);
}

TEST_CASE("particle kernels are correct for particles in the wrong cells")
{
  const int order = GENERATE(1, 2, 3, 4);
  Problem   sorted({false, true, true}, 0.2, order);
  Problem   scalar({false, true, true}, 0.2, order);
  for (auto* problem : {&sorted, &scalar}) {
    auto& p = problem->particle();
    for (int ip = 0; ip < p.Np / 2; ++ip) {
      for (int c = 0; c < nix::Particle::Nc; ++c) {
        std::swap(p.xu(ip, c), p.xu(p.Np - 1 - ip, c));
      }
    }
  }
  REQUIRE(sorted.count_crossed() > 0.5);
  compare_kernels(sorted, scalar);
}

TEST_CASE("particle push enforces the cell CFL condition")
{
  const float64 speed = GENERATE(1.001, -1.001, std::nan(""));
  const int     c     = GENERATE(3, 4, 5);
  Problem       problem({false, true, true}, 0.2);
  auto&         p   = problem.particle();
  p.xu(p.Np - 1, c) = speed * 0.5 / time_step;
  REQUIRE_THROWS_AS(hybrid::engine::push_particles(problem.chunk.state().particles, problem.field,
                                                   time_step, light_speed,
                                                   problem.chunk.get_order()),
                    std::runtime_error);
}

TEST_CASE("particle push checks the velocity after the acceleration")
{
  Problem problem({false, true, true}, 0.2);
  for (size_t i = 0; i < problem.field.size(); i += hybrid::num_field_components) {
    problem.field.data()[i] = 100;
  }
  REQUIRE_THROWS_AS(hybrid::engine::push_particles(problem.chunk.state().particles, problem.field,
                                                   time_step, light_speed,
                                                   problem.chunk.get_order()),
                    std::runtime_error);
}

TEST_CASE("particle kernels refuse particles that are not sorted")
{
  Problem problem({false, false, true}, 0.2);
  problem.particle().Np--;
  REQUIRE_THROWS_AS(hybrid::engine::push_particles(problem.chunk.state().particles, problem.field,
                                                   time_step, light_speed,
                                                   problem.chunk.get_order()),
                    std::logic_error);
}

TEST_CASE("push interpolates a linear field exactly for each order")
{
  const int order = GENERATE(1, 2, 3, 4);
  Problem   problem({false, true, true}, 0.3, order);
  auto&     p     = problem.particle();
  auto      state = problem.chunk.state();
  p.q             = 1;
  p.m             = 1;
  problem.field.fill(0);
  for (int iy = 0; iy < static_cast<int>(problem.field.shape()[1]); ++iy) {
    for (int ix = 0; ix < static_cast<int>(problem.field.shape()[2]); ++ix) {
      const float64 x = p.xmin + (ix - state.Lbx + 0.5) * p.delx;
      const float64 y = p.ymin + (iy - state.Lby + 0.5) * p.dely;
      problem.field(state.Lbz, iy, ix, hybrid::field_component::electric_x) = 0.3 * x - 0.2 * y;
    }
  }
  const auto before = problem.values();
  hybrid::engine::push_particles(state.particles, problem.field, time_step, light_speed, order);
  const auto after = problem.values();
  for (size_t i = 0; i < before.size(); i += nix::Particle::Nc) {
    const float64 x = before[i + 0] + 0.5 * time_step * before[i + 3];
    const float64 y = before[i + 1] + 0.5 * time_step * before[i + 4];
    REQUIRE(std::abs(after[i + 3] - before[i + 3] - time_step * (0.3 * x - 0.2 * y)) < 1.0e-14);
  }
}

TEST_CASE("deposit has the moments of the shape function of each order")
{
  const int order = GENERATE(1, 2, 3, 4);
  Problem   problem({false, false, true}, 0.3, order);
  auto&     p     = problem.particle();
  auto      state = problem.chunk.state();
  REQUIRE(state.boundary_margin == (order < 3 ? 2 : 3));

  // the particle in any position within a cell of the chunk, also outside of it
  for (float64 position : {-0.99, -0.5, -0.2, 0.0, 0.3, 0.5, 2.0, 2.49, 5.5, 5.99, 6.4, 6.99}) {
    p.Np       = 1;
    p.xu(0, 0) = std::clamp(position, 0.0, 5.99) * p.delx;
    problem.sort();
    p.xu(0, 0) = position * p.delx;
    hybrid::engine::deposit_moments(state.particles, state.moment_kinetic, order);

    float64 sum[3] = {0, 0, 0};
    for (int ix = 0; ix < static_cast<int>(state.moment_kinetic.shape()[2]); ++ix) {
      const float64 x = ix - state.Lbx + 0.5 - position;
      const float64 w = state.moment_kinetic(state.Lbz, state.Lby, ix, 0, 0) / p.m;
      sum[0] += w;
      sum[1] += w * x;
      sum[2] += w * x * x;
    }
    REQUIRE(std::abs(sum[0] - 1) < 1.0e-14);
    REQUIRE(std::abs(sum[1]) < 1.0e-14);
    if (order > 1) {
      REQUIRE(std::abs(sum[2] - (order + 1) / 12.0) < 1.0e-14);
    }
  }
}
