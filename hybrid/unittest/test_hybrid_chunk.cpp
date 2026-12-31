// -*- C++ -*-
#include "engine/interpolation.hpp"
#include "hybrid_chunk.hpp"
#include "test_hybrid_data.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace
{
template <typename Array>
void fill_sequence(Array& array, float64 offset)
{
  for (size_t i = 0; i < array.size(); ++i) {
    array.data()[i] = offset + static_cast<float64>(i);
  }
}

template <typename Array>
bool arrays_equal(const Array& lhs, const Array& rhs)
{
  return lhs.shape() == rhs.shape() && std::equal(lhs.begin(), lhs.end(), rhs.begin());
}

template <typename Array>
bool array_is_zero(const Array& array)
{
  return std::all_of(array.begin(), array.end(), [](auto value) { return value == 0; });
}

/// a chunk whose load and options the tests can read and set
class TestChunk : public hybrid::HybridChunk
{
public:
  using HybridChunk::HybridChunk;
  using HybridChunk::load;
  using HybridChunk::option;
};

TestChunk make_chunk()
{
  const Dims3D dims{2, 3, 4};
  const Bool3D has_dim{true, true, true};
  const int    offset[3] = {0, 0, 0};
  const int    global[3] = {2, 3, 4};
  nix::json    config    = {
      {"Ns", 2},
      {"cc", 10000.0},
      {"gamma", 5.0 / 3.0},
      {"delh", 0.25},
      {"option", {{"cell_load", 2.0}}},
  };

  TestChunk chunk(dims, has_dim, 7);
  chunk.set_global_context(offset, global);
  chunk.setup(config);
  chunk.set_workspace(hybrid::make_stage_workspace(chunk));
  return chunk;
}
} // namespace

TEST_CASE("HybridChunk allocates the legacy state layout")
{
  auto chunk = make_chunk();
  auto data  = hybrid_test::chunk_data(chunk);

  REQUIRE(data.boundary_margin == hybrid::required_margin(hybrid::default_shape_order));
  REQUIRE(data.order == hybrid::default_shape_order);
  REQUIRE(data.num_species == 2);
  REQUIRE(hybrid::fluid_component::electron_density == 0);
  REQUIRE(hybrid::fluid_component::ion_pressure == 9);
  REQUIRE(hybrid::field_component::electric_x == 0);
  REQUIRE(hybrid::field_component::magnetic_z == 5);
  REQUIRE(hybrid::moment_component::density == 0);
  REQUIRE(hybrid::moment_component::stress_zx == 9);
  REQUIRE(hybrid::current_component::charge == 0);
  REQUIRE(hybrid::current_component::current_z == 3);
  REQUIRE(data.fluid.shape() == std::array<size_t, 4>{6, 7, 8, 10});
  REQUIRE(data.field_cell.shape() == std::array<size_t, 4>{6, 7, 8, 6});
  REQUIRE(data.field_staggered.shape() == std::array<size_t, 4>{6, 7, 8, 6});
  REQUIRE(data.moment_kinetic.shape() == std::array<size_t, 5>{6, 7, 8, 2, 10});
  REQUIRE(data.current_kinetic.shape() == std::array<size_t, 4>{6, 7, 8, 4});
  REQUIRE(data.phase_cell.shape() == std::array<size_t, 5>{6, 7, 8, 3, 3});
  REQUIRE(data.mc2.phase_face.shape() == std::array<size_t, 5>{6, 7, 8, 3, 3});
  REQUIRE(data.curl_b.shape() == std::array<size_t, 4>{6, 7, 8, 3});
  REQUIRE(data.ohm.moment.shape() == std::array<size_t, 4>{6, 7, 8, 10});
  REQUIRE(data.mc2.fluid_flux.shape() == std::array<size_t, 5>{6, 7, 8, 3, 5});
  REQUIRE(data.mc2.edge_electric.shape() == std::array<size_t, 4>{6, 7, 8, 6});
  REQUIRE(data.work_fluid.shape() == std::array<size_t, 4>{6, 7, 8, 10});
  REQUIRE(data.work_field_cell.shape() == std::array<size_t, 4>{6, 7, 8, 6});
  REQUIRE(data.work_field_staggered.shape() == std::array<size_t, 4>{6, 7, 8, 6});
  REQUIRE(data.mc2.face_field_x.shape() == std::array<size_t, 4>{6, 7, 8, 6});
  REQUIRE(data.mc2.face_field_y.shape() == std::array<size_t, 4>{6, 7, 8, 6});
  REQUIRE(data.mc2.face_field_z.shape() == std::array<size_t, 4>{6, 7, 8, 6});
  REQUIRE(data.ohm.source.shape() == std::array<size_t, 4>{6, 7, 8, 4});
  REQUIRE(data.filter_scratch.shape() == std::array<size_t, 3>{6, 7, 8});
  REQUIRE(data.particles.size() == 2);
  REQUIRE(data.particles[0]->Np == 0);
  REQUIRE(data.particles[0]->Np_total == nix::Particle::alloc_unit);
  REQUIRE(data.particles[0]->q == 0);
  REQUIRE(data.particles[0]->m == 0);
  REQUIRE(chunk.load[hybrid::LoadCell] == 2.0);
  REQUIRE(chunk.load[hybrid::LoadParticle] == 0.0);
}

TEST_CASE("HybridChunk serialization preserves the time history of the ab3 scheme")
{
  // only a chunk of the ab3 scheme has a history
  REQUIRE(make_chunk().state().magnetic_grid == hybrid::MagneticGrid::Face);
  REQUIRE(make_chunk().state().history.size() == 0);
  REQUIRE(make_chunk().state().electric_history.size() == 0);

  const Dims3D dims{2, 3, 4};
  const Bool3D has_dim{true, true, true};
  const int    offset[3] = {0, 0, 0};
  const int    global[3] = {2, 3, 4};
  nix::json    config    = {
      {"Ns", 1}, {"cc", 20.0}, {"gamma", 5.0 / 3.0}, {"delh", 1.0}, {"scheme", "ab3"}};
  TestChunk source(dims, has_dim);
  source.set_global_context(offset, global);
  source.setup(config);

  auto src = source.state();
  REQUIRE(src.magnetic_grid == hybrid::MagneticGrid::Corner);
  REQUIRE(src.history.shape() == std::array<size_t, 4>{6, 7, 8, 8});
  REQUIRE(src.history_count == 0);
  fill_sequence(src.history, 80);
  src.history_count = 2;
  REQUIRE(src.electric_history.shape() == std::array<size_t, 4>{6, 7, 8, 9});
  REQUIRE(src.electric_history_count == 0);
  fill_sequence(src.electric_history, 90);
  src.electric_history_count = 3;

  std::vector<uint8_t> buffer(source.pack(nullptr, 0));
  source.pack(buffer.data(), 0);
  TestChunk restored(dims, has_dim);
  REQUIRE(restored.unpack(buffer.data(), 0) == static_cast<int>(buffer.size()));

  auto dst = restored.state();
  REQUIRE(dst.magnetic_grid == hybrid::MagneticGrid::Corner);
  REQUIRE(dst.history_count == 2);
  REQUIRE(arrays_equal(dst.history, src.history));
  REQUIRE(dst.electric_history_count == 3);
  REQUIRE(arrays_equal(dst.electric_history, src.electric_history));

  // a buffer of another layout is refused: the mark is before the number of solutions
  const int  mark  = 0x41423302;
  const auto first = reinterpret_cast<const uint8_t*>(&mark);
  const auto found = std::search(buffer.begin(), buffer.end(), first, first + sizeof(mark));
  REQUIRE(found != buffer.end());
  *found ^= 1;
  TestChunk refused(dims, has_dim);
  REQUIRE_THROWS_AS(refused.unpack(buffer.data(), 0), std::runtime_error);
}

TEST_CASE("HybridChunk serialization preserves accepted state only")
{
  auto source = make_chunk();
  auto src    = hybrid_test::chunk_data(source);

  fill_sequence(src.fluid, 30);
  fill_sequence(src.field_cell, 40);
  fill_sequence(src.field_staggered, 50);
  fill_sequence(src.electron_entropy, 55);
  fill_sequence(src.moment_kinetic, 60);
  fill_sequence(src.current_kinetic, 70);

  fill_sequence(src.phase_cell, 120);
  fill_sequence(src.mc2.phase_face, 130);
  fill_sequence(src.curl_b, 140);
  fill_sequence(src.ohm.moment, 150);
  fill_sequence(src.mc2.fluid_flux, 170);
  fill_sequence(src.mc2.edge_electric, 180);
  fill_sequence(src.work_fluid, 190);
  fill_sequence(src.work_field_cell, 200);
  fill_sequence(src.work_field_staggered, 210);
  fill_sequence(src.mc2.face_field_x, 240);
  fill_sequence(src.mc2.face_field_y, 250);
  fill_sequence(src.mc2.face_field_z, 260);
  fill_sequence(src.ohm.source, 270);
  fill_sequence(src.filter_scratch, 280);

  for (int species = 0; species < src.num_species; ++species) {
    auto& particle = *src.particles[species];
    particle.Np    = 3;
    particle.q     = 2.0 + species;
    particle.m     = 4.0 + species;
    fill_sequence(particle.xu, 300 + 10 * species);
    fill_sequence(particle.xv, 400 + 10 * species);
    for (size_t i = 0; i < particle.gindex.size(); ++i) {
      particle.gindex.data()[i] = static_cast<int32>(i + species);
    }
    for (size_t i = 0; i < particle.pindex.size(); ++i) {
      particle.pindex.data()[i] = static_cast<int32>(2 * i + species);
    }
    for (size_t i = 0; i < particle.pcount.size(); ++i) {
      particle.pcount.data()[i] = static_cast<int32>(3 * i + species);
    }
  }
  source.load[hybrid::LoadCell]     = 3.5;
  source.load[hybrid::LoadParticle] = 7.5;

  const int size = source.pack(nullptr, 0);
  REQUIRE(source.get_size_byte() == size);
  std::vector<uint8_t> buffer(size);
  REQUIRE(source.pack(buffer.data(), 0) == size);

  const Dims3D dims{2, 3, 4};
  const Bool3D has_dim{true, true, true};
  TestChunk    restored(dims, has_dim);
  REQUIRE(restored.unpack(buffer.data(), 0) == size);

  // the workspace is not serialized: the application attaches a new, zero-filled one
  REQUIRE_FALSE(restored.has_workspace());
  REQUIRE_THROWS_AS(restored.workspace<hybrid::StageWorkspace>(), std::logic_error);
  restored.set_workspace(hybrid::make_stage_workspace(restored));
  auto dst = hybrid_test::chunk_data(restored);

  REQUIRE(restored.get_id() == source.get_id());
  REQUIRE(dst.order == src.order);
  REQUIRE(dst.num_species == src.num_species);
  REQUIRE(dst.light_speed == src.light_speed);
  REQUIRE(dst.adiabatic_index == src.adiabatic_index);
  REQUIRE(restored.load == source.load);
  REQUIRE(restored.option == source.option);
  REQUIRE(arrays_equal(dst.fluid, src.fluid));
  REQUIRE(arrays_equal(dst.field_cell, src.field_cell));
  REQUIRE(arrays_equal(dst.field_staggered, src.field_staggered));
  REQUIRE(arrays_equal(dst.electron_entropy, src.electron_entropy));
  REQUIRE(arrays_equal(dst.moment_kinetic, src.moment_kinetic));
  REQUIRE(arrays_equal(dst.current_kinetic, src.current_kinetic));

  REQUIRE(dst.particles.size() == src.particles.size());
  for (int species = 0; species < dst.num_species; ++species) {
    const auto& lhs = *src.particles[species];
    const auto& rhs = *dst.particles[species];
    REQUIRE(rhs.Np_total == lhs.Np_total);
    REQUIRE(rhs.Np == lhs.Np);
    REQUIRE(rhs.Ng == lhs.Ng);
    REQUIRE(rhs.q == lhs.q);
    REQUIRE(rhs.m == lhs.m);
    REQUIRE(rhs.has_xdim == lhs.has_xdim);
    REQUIRE(rhs.has_ydim == lhs.has_ydim);
    REQUIRE(rhs.has_zdim == lhs.has_zdim);
    REQUIRE(rhs.Lbx == lhs.Lbx);
    REQUIRE(rhs.Ubx == lhs.Ubx);
    REQUIRE(rhs.Lby == lhs.Lby);
    REQUIRE(rhs.Uby == lhs.Uby);
    REQUIRE(rhs.Lbz == lhs.Lbz);
    REQUIRE(rhs.Ubz == lhs.Ubz);
    REQUIRE(rhs.delx == lhs.delx);
    REQUIRE(rhs.dely == lhs.dely);
    REQUIRE(rhs.delz == lhs.delz);
    REQUIRE(rhs.xmin == lhs.xmin);
    REQUIRE(rhs.xmax == lhs.xmax);
    REQUIRE(rhs.ymin == lhs.ymin);
    REQUIRE(rhs.ymax == lhs.ymax);
    REQUIRE(rhs.zmin == lhs.zmin);
    REQUIRE(rhs.zmax == lhs.zmax);
    REQUIRE(rhs.xmin_global == lhs.xmin_global);
    REQUIRE(rhs.xmax_global == lhs.xmax_global);
    REQUIRE(rhs.ymin_global == lhs.ymin_global);
    REQUIRE(rhs.ymax_global == lhs.ymax_global);
    REQUIRE(rhs.zmin_global == lhs.zmin_global);
    REQUIRE(rhs.zmax_global == lhs.zmax_global);
    REQUIRE(arrays_equal(rhs.xu, lhs.xu));
    REQUIRE(arrays_equal(rhs.xv, lhs.xv));
    REQUIRE(arrays_equal(rhs.gindex, lhs.gindex));
    REQUIRE(arrays_equal(rhs.pindex, lhs.pindex));
    REQUIRE(arrays_equal(rhs.pcount, lhs.pcount));
  }

  REQUIRE(array_is_zero(dst.phase_cell));
  REQUIRE(array_is_zero(dst.mc2.phase_face));
  REQUIRE(array_is_zero(dst.curl_b));
  REQUIRE(array_is_zero(dst.ohm.moment));
  REQUIRE(array_is_zero(dst.mc2.fluid_flux));
  REQUIRE(array_is_zero(dst.mc2.edge_electric));
  REQUIRE(array_is_zero(dst.work_fluid));
  REQUIRE(array_is_zero(dst.work_field_cell));
  REQUIRE(array_is_zero(dst.work_field_staggered));
  REQUIRE(array_is_zero(dst.mc2.face_field_x));
  REQUIRE(array_is_zero(dst.mc2.face_field_y));
  REQUIRE(array_is_zero(dst.mc2.face_field_z));
  REQUIRE(array_is_zero(dst.ohm.source));
  REQUIRE(array_is_zero(dst.filter_scratch));
  REQUIRE(restored.get_size_byte() == size);

  restored.reset_load();
  REQUIRE(restored.load[hybrid::LoadCell] == 2.0);
  REQUIRE(restored.load[hybrid::LoadParticle] == 0.25);
  for (auto& particle : dst.particles) {
    for (int ip = 0; ip < particle->Np; ++ip) {
      particle->xu(ip, 0) = 0.5 * (particle->xmin + particle->xmax);
      particle->xu(ip, 1) = 0.5 * (particle->ymin + particle->ymax);
      particle->xu(ip, 2) = 0.5 * (particle->zmin + particle->zmax);
    }
    particle->count(0, particle->Np - 1, true, restored.get_order());
    particle->sort();
    REQUIRE(particle->Np == 3);
  }
}

TEST_CASE("HybridChunk rejects serialization during an active exchange")
{
  auto chunk       = make_chunk();
  auto buffer      = chunk.get_mpi_buffer(hybrid::BoundaryCopy10);
  buffer->sendwait = true;

  REQUIRE_FALSE(chunk.exchanges_idle());
  REQUIRE_THROWS_AS(chunk.get_size_byte(), std::runtime_error);

  buffer->sendwait = false;
  REQUIRE(chunk.exchanges_idle());
  REQUIRE_NOTHROW(chunk.get_size_byte());
}

namespace
{
/// exposes the physical-boundary hooks of HybridChunk
class BoundaryChunk : public hybrid::HybridChunk
{
public:
  using hybrid::HybridChunk::fill_inactive_halo;
  using hybrid::HybridChunk::HybridChunk;
  using hybrid::HybridChunk::is_physical_boundary;
  using hybrid::HybridChunk::set_rotation_boundary;
  using hybrid::HybridChunk::set_mirror_boundary;
};

/// 2D chunk (z unused) whose x faces are physical boundaries and whose y faces are periodic
std::unique_ptr<BoundaryChunk> make_boundary_chunk()
{
  const Dims3D dims{1, 4, 6};
  const Bool3D has_dim{false, true, true};
  const int    offset[3] = {0, 0, 0};
  const int    global[3] = {1, 4, 6};
  nix::json    config    = {{"cc", 10000.0}, {"gamma", 5.0 / 3.0}, {"delh", 0.25}};

  auto chunk = std::make_unique<BoundaryChunk>(dims, has_dim, 3);
  chunk->set_global_context(offset, global);
  chunk->setup(config);
  chunk->set_workspace(hybrid::make_stage_workspace(*chunk));
  for (int dirz = -1; dirz <= 1; ++dirz) {
    for (int diry = -1; diry <= 1; ++diry) {
      for (int dirx = -1; dirx <= 1; ++dirx) {
        chunk->set_nb_rank(dirz, diry, dirx, dirx == 0 ? 0 : MPI_PROC_NULL);
      }
    }
  }
  return chunk;
}
} // namespace

TEST_CASE("HybridChunk without kinetic species has a zero kinetic current")
{
  const Dims3D dims{1, 3, 4};
  const Bool3D has_dim{false, true, true};
  const int    offset[3] = {0, 0, 0};
  const int    global[3] = {1, 3, 4};

  hybrid::HybridChunk chunk(dims, has_dim, 1);
  chunk.set_global_context(offset, global);
  nix::json config = {{"cc", 10000.0}, {"gamma", 5.0 / 3.0}, {"delh", 0.25}};
  chunk.setup(config);
  chunk.set_workspace(hybrid::make_stage_workspace(chunk));

  // the QNTF integrator reads current_kinetic, so it is allocated and zero even with Ns = 0
  auto data = hybrid_test::chunk_data(chunk);
  REQUIRE(data.num_species == 0);
  REQUIRE(data.particles.empty());
  REQUIRE(data.current_kinetic.shape() == std::array<size_t, 4>{5, 7, 8, 4});
  REQUIRE(array_is_zero(data.current_kinetic));
  REQUIRE(array_is_zero(data.moment_kinetic));
}

TEST_CASE("HybridChunk rejects the mirror boundary for the corner magnetic field")
{
  const int     offset[3] = {0, 0, 0};
  const int     global[3] = {1, 1, 8};
  BoundaryChunk chunk({1, 1, 8}, {false, false, true}, 1);
  nix::json     config = {
      {"Ns", 1}, {"cc", 1.0e+4}, {"gamma", 5.0 / 3.0}, {"delh", 0.25}, {"scheme", "ab3"}};
  chunk.set_global_context(offset, global);
  chunk.setup(config);
  REQUIRE_THROWS_AS(chunk.set_mirror_boundary(hybrid::HybridChunk::halo_field_staggered()),
                    std::logic_error);
}

TEST_CASE("HybridChunk rotation wall reverses the components perpendicular to the axis")
{
  // the x faces are walls, with the axis along y
  auto      chunk = make_boundary_chunk();
  auto      data  = hybrid_test::chunk_data(*chunk);
  const int lbx   = data.Lbx;
  const int ubx   = data.Ubx;

  // the wall state is the mirrored one with the given components reversed in the ghost layers
  const auto check = [&](auto& array, const hybrid::HaloRequest& request,
                         const std::vector<int>& odd) {
    fill_sequence(array, 1000);
    chunk->set_mirror_boundary(request);
    const auto mirrored = nix::Array4D<float64>(array);
    fill_sequence(array, 1000);
    chunk->set_rotation_boundary(request, 1);

    for (int iz = 0; iz < static_cast<int>(array.shape()[0]); ++iz) {
      for (int iy = 0; iy < static_cast<int>(array.shape()[1]); ++iy) {
        for (int ix = 0; ix < static_cast<int>(array.shape()[2]); ++ix) {
          for (int c = 0; c < static_cast<int>(array.shape()[3]); ++c) {
            const bool    ghost = ix < lbx || ix > ubx;
            const bool    flip  = ghost && std::find(odd.begin(), odd.end(), c) != odd.end();
            const float64 value = mirrored(iz, iy, ix, c);
            REQUIRE(array(iz, iy, ix, c) == (flip ? -value : value));
          }
        }
      }
    }
  };

  namespace fc = hybrid::fluid_component;
  namespace ec = hybrid::field_component;
  namespace mc = hybrid::moment_component;

  SECTION("velocities of the fluid")
  {
    check(
        data.fluid, hybrid::HybridChunk::halo_fluid(),
        {fc::electron_velocity_x, fc::electron_velocity_z, fc::ion_velocity_x, fc::ion_velocity_z});
  }
  SECTION("the electric and the magnetic field")
  {
    check(data.field_cell, hybrid::HybridChunk::halo_field_cell(),
          {ec::electric_x, ec::electric_z, ec::magnetic_x, ec::magnetic_z});
  }
  SECTION("the staggered magnetic field, except its normal component on the wall itself")
  {
    const auto request = hybrid::HybridChunk::halo_field_staggered();
    fill_sequence(data.field_staggered, 1000);
    chunk->set_mirror_boundary(request);
    const auto mirrored = nix::Array4D<float64>(data.field_staggered);
    fill_sequence(data.field_staggered, 1000);
    chunk->set_rotation_boundary(request, 1);
    for (int ix = 0; ix < static_cast<int>(mirrored.shape()[2]); ++ix) {
      for (int c = 0; c < static_cast<int>(mirrored.shape()[3]); ++c) {
        const bool flip = (c == ec::magnetic_x && (ix < lbx - 1 || ix > ubx)) ||
                          (c == ec::magnetic_z && (ix < lbx || ix > ubx));
        const float64 value = mirrored(data.Lbz, data.Lby, ix, c);
        REQUIRE(data.field_staggered(data.Lbz, data.Lby, ix, c) == (flip ? -value : value));
      }
    }
  }
  SECTION("the moments of the rotated flow")
  {
    check(data.ohm.moment, hybrid::StageWorkspace::halo_ohm_moment(),
          {mc::momentum_x, mc::momentum_z, mc::stress_xy, mc::stress_yz});
  }
  SECTION("the electron entropy is only mirrored")
  {
    check(data.electron_entropy, hybrid::HybridChunk::halo_electron_entropy(), {});
  }
  SECTION("the phase speeds of the rotated flow")
  {
    const auto request = hybrid::StageWorkspace::halo_phase_cell();
    fill_sequence(data.phase_cell, 1000);
    chunk->set_mirror_boundary(request);
    const auto mirrored = nix::Array5D<float64>(data.phase_cell);
    fill_sequence(data.phase_cell, 1000);
    chunk->set_rotation_boundary(request, 1);
    for (int ix = 0; ix < static_cast<int>(mirrored.shape()[2]); ++ix) {
      const bool ghost = ix < lbx || ix > ubx;
      for (int dir = 0; dir < hybrid::num_phase_directions; ++dir) {
        for (int branch = 0; branch < hybrid::num_phase_branches; ++branch) {
          const int source = ghost && dir != 1 && branch < 2 ? 1 - branch : branch;
          REQUIRE(data.phase_cell(data.Lbz, data.Lby, ix, dir, branch) ==
                  mirrored(data.Lbz, data.Lby, ix, dir, source));
        }
      }
    }
  }
  SECTION("the axis must lie in the wall")
  {
    REQUIRE_THROWS_AS(chunk->set_rotation_boundary(hybrid::HybridChunk::halo_fluid(), 0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(chunk->set_rotation_boundary(hybrid::HybridChunk::halo_fluid(), 3),
                      std::invalid_argument);
  }
  SECTION("kinetic species are not supported")
  {
    REQUIRE_THROWS_AS(chunk->set_rotation_boundary(hybrid::HybridChunk::halo_moment(), 1),
                      std::logic_error);
  }
}

TEST_CASE("HybridChunk mirror boundary reflects the physical faces only")
{
  auto chunk = make_boundary_chunk();
  REQUIRE(chunk->is_physical_boundary(2, -1));
  REQUIRE(chunk->is_physical_boundary(2, +1));
  REQUIRE_FALSE(chunk->is_physical_boundary(1, -1)); // periodic
  REQUIRE_FALSE(chunk->is_physical_boundary(1, +1));
  REQUIRE_FALSE(chunk->is_physical_boundary(0, -1)); // unused direction
  REQUIRE_FALSE(chunk->is_physical_boundary(0, +1));

  auto       data = hybrid_test::chunk_data(*chunk);
  const int  nb   = data.boundary_margin;
  const int  lbx  = data.Lbx;
  const int  ubx  = data.Ubx;
  const auto fill = [&](auto& array) { fill_sequence(array, 1000); };

  SECTION("cell-centered values are mirrored about the boundary face")
  {
    fill(data.fluid);
    const auto before = nix::Array4D<float64>(data.fluid);
    chunk->set_mirror_boundary(hybrid::HybridChunk::halo_fluid());

    for (int iz = 0; iz < static_cast<int>(before.shape()[0]); ++iz) {
      for (int iy = 0; iy < static_cast<int>(before.shape()[1]); ++iy) {
        for (int ix = 0; ix < static_cast<int>(before.shape()[2]); ++ix) {
          int source = ix; // unchanged
          if (ix < lbx) {
            source = 2 * lbx - 1 - ix;
          } else if (ix > ubx) {
            source = 2 * ubx + 1 - ix;
          }
          for (int c = 0; c < static_cast<int>(before.shape()[3]); ++c) {
            REQUIRE(data.fluid(iz, iy, ix, c) == before(iz, iy, source, c));
          }
        }
      }
    }
  }

  SECTION("the normal magnetic component is mirrored about the boundary face it lives on")
  {
    fill(data.field_staggered);
    const auto before = nix::Array4D<float64>(data.field_staggered);
    chunk->set_mirror_boundary(hybrid::HybridChunk::halo_field_staggered());

    for (int iz = 0; iz < static_cast<int>(before.shape()[0]); ++iz) {
      for (int iy = 0; iy < static_cast<int>(before.shape()[1]); ++iy) {
        for (int ix = 0; ix < static_cast<int>(before.shape()[2]); ++ix) {
          for (int c = 0; c < static_cast<int>(before.shape()[3]); ++c) {
            int source = ix; // unchanged, including the electric components
            if (c == hybrid::field_component::magnetic_x) {
              // the face below cell lbx is lbx - 1 and is advanced, not mirrored
              if (ix < lbx - 1) {
                source = 2 * (lbx - 1) - ix;
              } else if (ix > ubx) {
                source = 2 * ubx - ix;
              }
            } else if (c > hybrid::field_component::magnetic_x) {
              if (ix < lbx) {
                source = 2 * lbx - 1 - ix;
              } else if (ix > ubx) {
                source = 2 * ubx + 1 - ix;
              }
            }
            REQUIRE(data.field_staggered(iz, iy, ix, c) == before(iz, iy, source, c));
          }
        }
      }
    }
  }

  SECTION("the edge electric field and accumulated moments are left alone")
  {
    fill(data.mc2.edge_electric);
    fill(data.moment_kinetic);
    const auto edge   = nix::Array4D<float64>(data.mc2.edge_electric);
    const auto moment = nix::Array5D<float64>(data.moment_kinetic);
    chunk->set_mirror_boundary(hybrid::StageWorkspace::halo_edge_electric());
    chunk->set_mirror_boundary(hybrid::HybridChunk::halo_moment_accum());
    REQUIRE(arrays_equal(data.mc2.edge_electric, edge));
    REQUIRE(arrays_equal(data.moment_kinetic, moment));
  }

  SECTION("the unused direction is filled from the interior plane after the mirror")
  {
    fill(data.fluid);
    chunk->set_mirror_boundary(hybrid::HybridChunk::halo_fluid());
    const auto mirrored = nix::Array4D<float64>(data.fluid);
    chunk->fill_inactive_halo(data.fluid);

    const int lbz = data.Lbz;
    REQUIRE(nb == 2);
    for (int iz = 0; iz < static_cast<int>(mirrored.shape()[0]); ++iz) {
      for (int iy = 0; iy < static_cast<int>(mirrored.shape()[1]); ++iy) {
        for (int ix = 0; ix < static_cast<int>(mirrored.shape()[2]); ++ix) {
          for (int c = 0; c < static_cast<int>(mirrored.shape()[3]); ++c) {
            REQUIRE(data.fluid(iz, iy, ix, c) == mirrored(lbz, iy, ix, c));
          }
        }
      }
    }
  }
}

TEST_CASE("HybridChunk owns a workspace attached after setup")
{
  const Dims3D dims{2, 3, 4};
  const Bool3D has_dim{true, true, true};
  const int    offset[3] = {0, 0, 0};
  const int    global[3] = {2, 3, 4};
  nix::json    config    = {{"Ns", 1}, {"cc", 10000.0}, {"gamma", 5.0 / 3.0}, {"delh", 0.25}};

  hybrid::HybridChunk chunk(dims, has_dim, 1);
  chunk.set_global_context(offset, global);
  chunk.setup(config);

  // setup allocates the accepted state only
  REQUIRE_FALSE(chunk.has_workspace());
  REQUIRE_THROWS_AS(chunk.workspace<hybrid::StageWorkspace>(), std::logic_error);
  REQUIRE(chunk.state().fluid.shape() == std::array<size_t, 4>{6, 7, 8, 10});

  // a new workspace is sized for the chunk and zero-filled
  auto workspace = hybrid::make_stage_workspace(chunk);
  REQUIRE(workspace->work_fluid.shape() == std::array<size_t, 4>{6, 7, 8, 10});
  REQUIRE(workspace->work_field_cell.shape() == std::array<size_t, 4>{6, 7, 8, 6});
  REQUIRE(workspace->filter_scratch.shape() == std::array<size_t, 3>{6, 7, 8});
  REQUIRE(array_is_zero(workspace->work_fluid));
  REQUIRE(array_is_zero(workspace->mc2.edge_electric));

  // the RK3 workspace adds the conserved variables of a stage and is also a stage workspace
  auto rk3 = hybrid::make_rk3_workspace(chunk);
  REQUIRE(rk3->work_conserved.shape() == std::array<size_t, 4>{6, 7, 8, 5});
  REQUIRE(array_is_zero(rk3->work_conserved));
  chunk.set_workspace(std::move(rk3));
  REQUIRE_NOTHROW(chunk.workspace<hybrid::StageWorkspace>());
  REQUIRE_NOTHROW(chunk.workspace<hybrid::Rk3Workspace>());

  chunk.set_workspace(std::move(workspace));
  REQUIRE(chunk.has_workspace());
  auto data = hybrid_test::chunk_data(chunk);
  REQUIRE(&data.fluid == &chunk.state().fluid);
  REQUIRE_THROWS_AS(chunk.workspace<hybrid::Rk3Workspace>(), std::logic_error);

  // a workspace of another type is rejected when the chunk needs its arrays
  struct OtherWorkspace : hybrid::Workspace {
  };
  chunk.set_workspace(std::make_unique<OtherWorkspace>());
  REQUIRE(chunk.has_workspace());
  REQUIRE_THROWS_AS(chunk.workspace<hybrid::StageWorkspace>(), std::logic_error);
}
