// -*- C++ -*-
#include "engine/interpolation.hpp"
#include "engine/moment.hpp"
#include "engine/particle.hpp"
#include "engine/particle_field.hpp"
#include "hybrid_chunk.hpp"
#include "scheme/scheme.hpp"
#include "test_hybrid_data.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace
{
hybrid::HybridChunk make_particle_chunk(int num_species = 1)
{
  const Dims3D        dims      = {4, 4, 4};
  const Bool3D        has_dim   = {true, true, true};
  const int           offset[3] = {0, 0, 0};
  const int           global[3] = {4, 4, 4};
  nix::json           config    = {{"Ns", num_species},
                                   {"cc", 10.0},
                                   {"gamma", 5.0 / 3.0},
                                   {"delh", 1.0},
                                   {"option", nix::json::object()}};
  hybrid::HybridChunk chunk(dims, has_dim);
  chunk.set_global_context(offset, global);
  chunk.setup(config);
  chunk.set_workspace(hybrid::make_stage_workspace(chunk));
  return chunk;
}

hybrid::HybridChunk make_particle_chunk_1d()
{
  const Dims3D        dims      = {1, 1, 4};
  const Bool3D        has_dim   = {false, false, true};
  const int           offset[3] = {0, 0, 0};
  const int           global[3] = {1, 1, 4};
  nix::json           config    = {{"Ns", 1},
                                   {"cc", 10.0},
                                   {"gamma", 5.0 / 3.0},
                                   {"delh", 1.0},
                                   {"option", nix::json::object()}};
  hybrid::HybridChunk chunk(dims, has_dim);
  chunk.set_global_context(offset, global);
  chunk.setup(config);
  chunk.set_workspace(hybrid::make_stage_workspace(chunk));
  return chunk;
}

void set_particle(nix::XtensorParticle& particle, const std::array<double, 3>& position,
                  const std::array<double, 3>& velocity, int64_t id)
{
  particle.Np = 1;
  for (int component = 0; component < 3; ++component) {
    particle.xu(0, component)     = position[component];
    particle.xu(0, component + 3) = velocity[component];
  }
  std::memcpy(&particle.xu(0, 6), &id, sizeof(id));
  particle.count(0, 0, true, hybrid::default_shape_order);
  particle.sort();
}

void sort_particle(nix::XtensorParticle& particle)
{
  particle.count(0, particle.Np - 1, true, hybrid::default_shape_order);
  particle.sort();
}

int64_t particle_id(const float64& slot)
{
  int64_t id = 0;
  std::memcpy(&id, &slot, sizeof(id));
  return id;
}
using Shape3D = hybrid::engine::ParticleShape<2, true, true, true>;
} // namespace

TEST_CASE("second-order particle shape has compact normalized support")
{
  auto  chunk    = make_particle_chunk();
  auto  data     = hybrid_test::chunk_data(chunk);
  auto& particle = *data.particles[0];

  // the stencil is the nearest cell center and its two neighbors
  const float64 at_center[3] = {1.5, 1.5, 1.5};
  const auto    center       = Shape3D(particle, at_center);
  REQUIRE(center.ix0 == particle.Lbx);
  REQUIRE(Shape3D::sx == 3);
  REQUIRE(center.wx[0] == 0.125);
  REQUIRE(center.wx[1] == 0.75);
  REQUIRE(center.wx[2] == 0.125);

  const float64 at_face[3] = {1.0, 1.0, 1.0};
  const auto    face       = Shape3D(particle, at_face);
  REQUIRE(face.ix0 == particle.Lbx);
  REQUIRE(face.wx[0] == 0.5);
  REQUIRE(face.wx[1] == 0.5);
  REQUIRE(face.wx[2] == 0.0);

  for (double x : {0.51, 1.0, 1.23, 1.5, 1.91}) {
    const float64 position[3] = {x, x, x};
    const auto    shape       = Shape3D(particle, position);
    REQUIRE(shape.wx[0] + shape.wx[1] + shape.wx[2] == Catch::Approx(1.0).margin(1.0e-14));
    // first moment: the weighted cell centers reproduce the position
    double mean = 0;
    for (int j = 0; j < 3; ++j) {
      mean += shape.wx[j] * (particle.xmin + particle.delx * (shape.ix0 + j - particle.Lbx + 0.5));
    }
    REQUIRE(mean == Catch::Approx(x).margin(1.0e-14));
  }
}

TEST_CASE("collocated interpolation reproduces uniform and linear fields")
{
  auto          chunk       = make_particle_chunk();
  auto          data        = hybrid_test::chunk_data(chunk);
  auto&         particle    = *data.particles[0];
  const float64 position[3] = {1.2, 1.7, 2.1};
  const auto    shape       = Shape3D(particle, position);

  for (int component = 0; component < hybrid::num_field_components; ++component) {
    for (int iz = 0; iz < static_cast<int>(data.field_cell.shape()[0]); ++iz) {
      for (int iy = 0; iy < static_cast<int>(data.field_cell.shape()[1]); ++iy) {
        for (int ix = 0; ix < static_cast<int>(data.field_cell.shape()[2]); ++ix) {
          const double x = particle.xmin + particle.delx * (ix - particle.Lbx + 0.5);
          const double y = particle.ymin + particle.dely * (iy - particle.Lby + 0.5);
          const double z = particle.zmin + particle.delz * (iz - particle.Lbz + 0.5);
          data.field_cell(iz, iy, ix, component) = component + 2.0 * x + 3.0 * y + 5.0 * z;
        }
      }
    }
  }

  float64 field[hybrid::num_field_components];
  hybrid::engine::interpolate_field(data.field_cell, shape, field);
  const double linear_value = 2.0 * position[0] + 3.0 * position[1] + 5.0 * position[2];
  for (int component = 0; component < 3; ++component) {
    REQUIRE(field[component] == Catch::Approx(component + linear_value).margin(1.0e-13));
    REQUIRE(field[component + 3] == Catch::Approx(component + 3 + linear_value).margin(1.0e-13));
  }
}

TEST_CASE("field at selected particles is the field of the push without its resistive part")
{
  const std::string scheme = GENERATE("pcc2", "ab3");
  const bool        is_3d  = GENERATE(true, false);
  const int         order  = GENERATE(1, 2, 3, 4);
  const float64     eta    = GENERATE(0.0, 0.3);
  INFO(scheme << ", 3D " << is_3d << ", order " << order << ", eta " << eta);

  const float64       light_speed = 10.0;
  const Dims3D        dims        = {is_3d ? 4 : 1, is_3d ? 4 : 1, 4};
  const Bool3D        has_dim     = {is_3d, is_3d, true};
  const int           offset[3]   = {0, 0, 0};
  const int           global[3]   = {dims[0], dims[1], dims[2]};
  nix::json           config      = {{"Ns", 2},     {"cc", light_speed}, {"gamma", 5.0 / 3.0},
                                     {"delh", 1.0}, {"order", order},    {"option", nix::json::object()}};
  hybrid::HybridChunk chunk(dims, has_dim);
  chunk.set_global_context(offset, global);
  chunk.setup(config);

  // linear E, and quadratic B with the linear curl (2y, 2z, 2x), or (0, 0, 2x) in 1D
  auto  data     = chunk.state();
  auto& particle = *data.particles[1];
  for (int iz = 0; iz < static_cast<int>(data.field_cell.shape()[0]); ++iz) {
    for (int iy = 0; iy < static_cast<int>(data.field_cell.shape()[1]); ++iy) {
      for (int ix = 0; ix < static_cast<int>(data.field_cell.shape()[2]); ++ix) {
        const double x = particle.xmin + particle.delx * (ix - particle.Lbx + 0.5);
        const double y = is_3d ? particle.ymin + particle.dely * (iy - particle.Lby + 0.5) : 0.0;
        const double z = is_3d ? particle.zmin + particle.delz * (iz - particle.Lbz + 0.5) : 0.0;
        for (int c = 0; c < 3; ++c) {
          data.field_cell(iz, iy, ix, c) = c + 2.0 * x + 3.0 * y + 5.0 * z;
        }
        data.field_cell(iz, iy, ix, 3) = z * z;
        data.field_cell(iz, iy, ix, 4) = x * x;
        data.field_cell(iz, iy, ix, 5) = y * y;
        // the corner of an index is the upper one of the cell
        const double xc                     = x + 0.5;
        const double yc                     = is_3d ? y + 0.5 : 0.0;
        const double zc                     = is_3d ? z + 0.5 : 0.0;
        data.field_staggered(iz, iy, ix, 3) = zc * zc;
        data.field_staggered(iz, iy, ix, 4) = xc * xc;
        data.field_staggered(iz, iy, ix, 5) = yc * yc;
      }
    }
  }
  const auto field_cell = data.field_cell;

  // the particles reach the ghost cells on both sides; the second one is not selected
  const double position[3][3] = {{0.05, 3.95, 0.1}, {1.0, 1.0, 1.0}, {3.9, 0.02, 2.6}};
  particle.Np                 = 3;
  for (int ip = 0; ip < 3; ++ip) {
    for (int c = 0; c < 3; ++c) {
      particle.xu(ip, c) = position[ip][c];
    }
  }

  const std::vector<int> index = {2, 0};
  std::vector<float64>   eb(12);

  hybrid::Model model;
  model.scheme      = scheme;
  model.resistivity = eta * light_speed * light_speed;
  const auto param  = hybrid::make_push_parameters(model, chunk, 0.01, 1.0);
  const auto field  = hybrid::make_scheme(model)->get_particle_field(
      chunk, param, hybrid::engine::get_shape_reach(order));
  hybrid::engine::gather_particle_field(chunk, particle, field, index, eb.data());

  for (int i = 0; i < 2; ++i) {
    const double x       = position[index[i]][0];
    const double y       = is_3d ? position[index[i]][1] : 0.0;
    const double z       = is_3d ? position[index[i]][2] : 0.0;
    const double curl[3] = {2 * y, 2 * z, 2 * x};
    for (int c = 0; c < 3; ++c) {
      const double electric = c + 2.0 * x + 3.0 * y + 5.0 * z - eta * light_speed * curl[c];
      REQUIRE(eb[6 * i + c] == Catch::Approx(electric).margin(1.0e-11));
    }

    // the interpolation of a quadratic function adds the second moment of the shape function,
    // which does not depend on the position for order 2 and higher
    const double second = eb[6 * i + 4] - x * x;
    REQUIRE(second >= 0.0);
    REQUIRE(second <= 0.5);
    if (order == 2) {
      REQUIRE(second == Catch::Approx(0.25).margin(1.0e-11));
    }
    if (is_3d == false) {
      REQUIRE(eb[6 * i + 3] == 0.0);
      REQUIRE(eb[6 * i + 5] == 0.0);
    }
  }
  REQUIRE(data.field_cell == field_cell);
}

TEST_CASE("particle push samples a nonuniform field after the first half drift")
{
  auto  chunk    = make_particle_chunk();
  auto  data     = hybrid_test::chunk_data(chunk);
  auto& particle = *data.particles[0];
  particle.q     = 2.0;
  particle.m     = 4.0;
  set_particle(particle, {1.8, 1.5, 1.5}, {1.0, 0.0, 0.0}, 3);
  data.field_cell.fill(0);
  for (int iz = 0; iz < static_cast<int>(data.field_cell.shape()[0]); ++iz) {
    for (int iy = 0; iy < static_cast<int>(data.field_cell.shape()[1]); ++iy) {
      for (int ix = 0; ix < static_cast<int>(data.field_cell.shape()[2]); ++ix) {
        const double x                 = particle.xmin + particle.delx * (ix - particle.Lbx + 0.5);
        data.field_cell(iz, iy, ix, 0) = x;
      }
    }
  }

  const float64 initial[3] = {1.8, 1.5, 1.5};
  REQUIRE(Shape3D(particle, initial).ix0 == particle.Lbx);
  hybrid::engine::push_particles(data.particles, data.field_cell, 0.4, data.light_speed,
                                 data.order);
  REQUIRE(particle.xu(0, 3) == Catch::Approx(1.4).margin(1.0e-14));
  REQUIRE(particle.xu(0, 0) == Catch::Approx(2.28).margin(1.0e-14));
}

TEST_CASE("Buneman-Boris push preserves rollback state and raw ID bits")
{
  auto  chunk      = make_particle_chunk();
  auto  data       = hybrid_test::chunk_data(chunk);
  auto& particle   = *data.particles[0];
  particle.q       = 2.0;
  particle.m       = 1.0;
  const int64_t id = 0x7ff8000000000042LL;
  set_particle(particle, {1.5, 1.5, 1.5}, {0.1, 0.0, 0.0}, id);
  data.field_cell.fill(0);
  xt::view(data.field_cell, xt::all(), xt::all(), xt::all(), 0).fill(1.0);

  hybrid::engine::save_particles(data.particles);
  hybrid::engine::push_particles(data.particles, data.field_cell, 0.2, data.light_speed,
                                 data.order);
  REQUIRE(particle.xu(0, 3) == Catch::Approx(0.5).margin(1.0e-14));
  REQUIRE(particle.xu(0, 0) == Catch::Approx(1.56).margin(1.0e-14));
  REQUIRE(particle_id(particle.xu(0, 6)) == id);
  REQUIRE(particle_id(particle.xv(0, 6)) == id);

  hybrid::engine::rollback_particles(data.particles);
  REQUIRE(particle.xu(0, 0) == 1.5);
  REQUIRE(particle.xu(0, 3) == 0.1);
  REQUIRE(particle_id(particle.xu(0, 6)) == id);
  REQUIRE(particle.xv(0, 0) == Catch::Approx(1.56).margin(1.0e-14));
}

TEST_CASE("first-corrector deposition preserves a bitwise accepted particle snapshot")
{
  auto  chunk    = make_particle_chunk();
  auto  data     = hybrid_test::chunk_data(chunk);
  auto& particle = *data.particles[0];
  particle.q     = 0;
  particle.m     = 1;
  particle.Np    = 3;
  particle.xu.fill(0);
  particle.xv.fill(-1);
  for (int ip = 0; ip < particle.Np; ++ip) {
    particle.xu(ip, 0) = 3.5 - ip;
    particle.xu(ip, 1) = 1.5;
    particle.xu(ip, 2) = 1.5;
    particle.xu(ip, 3) = 0.1 * (ip + 1);
    const int64_t id   = 20 + ip;
    std::memcpy(&particle.xu(ip, 6), &id, sizeof(id));
  }
  sort_particle(particle);
  std::vector<float64> accepted(static_cast<size_t>(particle.Np) * nix::Particle::Nc);
  std::memcpy(accepted.data(), particle.xu.data(), accepted.size() * sizeof(float64));
  data.field_cell.fill(0);

  hybrid::engine::save_particles(data.particles);
  hybrid::engine::push_particles(data.particles, data.field_cell, 0.1, data.light_speed,
                                 data.order);
  hybrid::engine::deposit_moments(data.particles, data.moment_kinetic, data.order);
  hybrid::engine::rollback_particles(data.particles);

  REQUIRE(std::memcmp(particle.xu.data(), accepted.data(), accepted.size() * sizeof(float64)) == 0);
  for (int ip = 0; ip < particle.Np; ++ip) {
    REQUIRE(particle_id(particle.xu(ip, 6)) == 22 - ip);
  }
}

TEST_CASE("Buneman-Boris magnetic rotation matches the legacy formula")
{
  auto  chunk    = make_particle_chunk();
  auto  data     = hybrid_test::chunk_data(chunk);
  auto& particle = *data.particles[0];
  particle.q     = 1.0;
  particle.m     = 1.0;
  set_particle(particle, {1.5, 1.5, 1.5}, {1.0, 0.0, 0.0}, 9);
  data.field_cell.fill(0);
  xt::view(data.field_cell, xt::all(), xt::all(), xt::all(), hybrid::field_component::magnetic_z)
      .fill(10.0);

  hybrid::engine::push_particles(data.particles, data.field_cell, 0.2, data.light_speed,
                                 data.order);
  const double magnetic_impulse = 0.1;
  REQUIRE(particle.xu(0, 3) == Catch::Approx((1.0 - magnetic_impulse * magnetic_impulse) /
                                             (1.0 + magnetic_impulse * magnetic_impulse))
                                   .margin(1.0e-14));
  REQUIRE(particle.xu(0, 4) ==
          Catch::Approx(-2.0 * magnetic_impulse / (1.0 + magnetic_impulse * magnetic_impulse))
              .margin(1.0e-14));
  REQUIRE(particle.xu(0, 5) == 0.0);
}

TEST_CASE("particle push enforces the cell CFL precondition")
{
  auto  chunk    = make_particle_chunk();
  auto  data     = hybrid_test::chunk_data(chunk);
  auto& particle = *data.particles[0];
  particle.q     = 0;
  particle.m     = 1;
  set_particle(particle, {1.5, 1.5, 1.5}, {4.0, 0.0, 0.0}, 1);
  REQUIRE_THROWS_AS(hybrid::engine::push_particles(data.particles, data.field_cell, 0.25,
                                                   data.light_speed, data.order),
                    std::runtime_error);
}

TEST_CASE("inactive axes use the center field plane but retain transverse drift and CFL")
{
  auto  chunk    = make_particle_chunk_1d();
  auto  data     = hybrid_test::chunk_data(chunk);
  auto& particle = *data.particles[0];
  particle.q     = 0;
  particle.m     = 1;
  set_particle(particle, {1.2, 0.0, 0.0}, {0.0, 2.0, -3.0}, 1);
  data.field_cell.fill(-100);
  for (int ix = 0; ix < static_cast<int>(data.field_cell.shape()[2]); ++ix) {
    for (int component = 0; component < hybrid::num_field_components; ++component) {
      data.field_cell(data.Lbz, data.Lby, ix, component) = component + 1;
    }
  }

  const float64 position[3] = {1.2, 17.0, -23.0};
  const auto    shape = hybrid::engine::ParticleShape<2, false, false, true>(particle, position);
  REQUIRE(shape.iz0 == data.Lbz);
  REQUIRE(shape.iy0 == data.Lby);
  REQUIRE(shape.sz == 1);
  REQUIRE(shape.sy == 1);
  float64 field[hybrid::num_field_components];
  hybrid::engine::interpolate_field(data.field_cell, shape, field);
  for (int component = 0; component < hybrid::num_field_components; ++component) {
    REQUIRE(field[component] == Catch::Approx(component + 1).margin(1.0e-14));
  }

  hybrid::engine::push_particles(data.particles, data.field_cell, 0.1, data.light_speed,
                                 data.order);
  REQUIRE(particle.xu(0, 1) == Catch::Approx(0.2).margin(1.0e-14));
  REQUIRE(particle.xu(0, 2) == Catch::Approx(-0.3).margin(1.0e-14));
}
