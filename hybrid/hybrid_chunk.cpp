// -*- C++ -*-
#include "hybrid_chunk.hpp"

#include "hybrid_halo.hpp"

#include "engine/corner.hpp"
#include "engine/interpolation.hpp"

#include "nix/xtensor/xtensor_halo3d.hpp"

#include <xtensor/xstrided_view.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace hybrid
{
namespace
{
/// marks the layout of a serialized chunk of the ab3 scheme; checkpoints without it are older
constexpr int corner_layout = 0x41423302;
} // namespace

HybridChunk::HybridChunk(Dims3D dims, Bool3D has_dim, int id)
    : base_type(dims, has_dim, id), order(particle_order), num_species(0), light_speed(0),
      adiabatic_index(0), magnetic_grid(MagneticGrid::Face), history_count(0),
      electric_history_count(0)
{
  load.resize(NumLoadModes);
  mpibufvec.resize(NumBoundaryModes);
  for (int i = 0; i < NumBoundaryModes; i++) {
    mpibufvec[i]       = std::make_shared<MpiBuffer>();
    mpibufvec[i]->mode = i;
  }
  reset_load();
}

void HybridChunk::set_workspace(std::unique_ptr<Workspace> workspace)
{
  workspace_ = std::move(workspace);
}

bool HybridChunk::has_workspace() const
{
  return workspace_ != nullptr;
}

HybridChunk::StateView HybridChunk::state()
{
  // clang-format off
  return {boundary_margin,
          Lbx,
          Ubx,
          Lby,
          Uby,
          Lbz,
          Ubz,
          order,
          num_species,
          light_speed,
          adiabatic_index,
          fluid,
          field_cell,
          field_staggered,
          electron_entropy,
          moment_kinetic,
          current_kinetic,
          particles,
          magnetic_grid,
          history,
          history_count,
          electric_history,
          electric_history_count};
  // clang-format on
}

int HybridChunk::get_order() const
{
  return order;
}

int HybridChunk::get_num_species() const
{
  return num_species;
}

bool HybridChunk::initialize_electron_entropy()
{
  bool valid = true;
  for (int iz = Lbz; iz <= Ubz; ++iz) {
    for (int iy = Lby; iy <= Uby; ++iy) {
      for (int ix = Lbx; ix <= Ubx; ++ix) {
        const float64 density  = fluid(iz, iy, ix, fluid_component::electron_density);
        const float64 pressure = fluid(iz, iy, ix, fluid_component::electron_pressure);
        const float64 entropy  = pressure / std::pow(density, adiabatic_index);
        valid                  = valid && density > 0 && std::isfinite(entropy) && entropy >= 0;
        electron_entropy(iz, iy, ix, 0) = entropy;
      }
    }
  }
  return valid;
}

int64_t HybridChunk::get_size_byte() const
{
  return const_cast<HybridChunk*>(this)->pack(nullptr, 0);
}

int HybridChunk::pack(void* buffer, int address)
{
  if (!exchanges_idle()) {
    throw std::runtime_error("cannot serialize HybridChunk during an active boundary exchange");
  }

  int count = base_type::pack(buffer, address);

  count += nix::memcpy_count(buffer, &order, sizeof(order), count, 0);
  count += nix::memcpy_count(buffer, &num_species, sizeof(num_species), count, 0);
  count += nix::memcpy_count(buffer, &light_speed, sizeof(light_speed), count, 0);
  count += nix::memcpy_count(buffer, &adiabatic_index, sizeof(adiabatic_index), count, 0);
  count += nix::memcpy_count(buffer, &magnetic_grid, sizeof(magnetic_grid), count, 0);
  count += nix::memcpy_count(buffer, &history_count, sizeof(history_count), count, 0);
  if (magnetic_grid == MagneticGrid::Corner) {
    int layout = corner_layout;
    count += nix::memcpy_count(buffer, &layout, sizeof(layout), count, 0);
    count += nix::memcpy_count(buffer, &electric_history_count, sizeof(electric_history_count),
                               count, 0);
  }

  auto pack_array = [&](auto& array) {
    using value_type = typename std::decay_t<decltype(array)>::value_type;
    count += nix::memcpy_count(buffer, array.data(), array.size() * sizeof(value_type), count, 0);
  };

  pack_array(fluid);
  pack_array(field_cell);
  pack_array(field_staggered);
  pack_array(electron_entropy);
  pack_array(moment_kinetic);
  pack_array(current_kinetic);
  pack_array(history);
  pack_array(electric_history);

  for (auto& particle : particles) {
    count = particle->pack(buffer, count);
  }

  return count;
}

int HybridChunk::unpack(void* buffer, int address)
{
  int count = base_type::unpack(buffer, address);

  count += nix::memcpy_count(&order, buffer, sizeof(order), 0, count);
  count += nix::memcpy_count(&num_species, buffer, sizeof(num_species), 0, count);
  count += nix::memcpy_count(&light_speed, buffer, sizeof(light_speed), 0, count);
  count += nix::memcpy_count(&adiabatic_index, buffer, sizeof(adiabatic_index), 0, count);
  count += nix::memcpy_count(&magnetic_grid, buffer, sizeof(magnetic_grid), 0, count);
  // allocate() resets the numbers of steps in the histories
  int steps     = 0;
  int solutions = 0;
  count += nix::memcpy_count(&steps, buffer, sizeof(steps), 0, count);
  if (magnetic_grid == MagneticGrid::Corner) {
    int layout = 0;
    count += nix::memcpy_count(&layout, buffer, sizeof(layout), 0, count);
    if (layout != corner_layout) {
      throw std::runtime_error(
          "the Hybrid checkpoint of the ab3 scheme is from an older version of "
          "the code and cannot be restarted");
    }
    count += nix::memcpy_count(&solutions, buffer, sizeof(solutions), 0, count);
  }

  allocate();
  history_count          = steps;
  electric_history_count = solutions;

  auto unpack_array = [&](auto& array) {
    using value_type = typename std::decay_t<decltype(array)>::value_type;
    count += nix::memcpy_count(array.data(), buffer, array.size() * sizeof(value_type), 0, count);
  };

  unpack_array(fluid);
  unpack_array(field_cell);
  unpack_array(field_staggered);
  unpack_array(electron_entropy);
  unpack_array(moment_kinetic);
  unpack_array(current_kinetic);
  unpack_array(history);
  unpack_array(electric_history);

  particles.resize(num_species);
  for (auto& particle : particles) {
    particle = std::make_shared<nix::XtensorParticle>();
    count    = particle->unpack(buffer, count);
  }

  return count;
}

void HybridChunk::allocate()
{
  const size_t nz = dims[0] + 2 * boundary_margin;
  const size_t ny = dims[1] + 2 * boundary_margin;
  const size_t nx = dims[2] + 2 * boundary_margin;
  const size_t ns = num_species;

  fluid.resize({nz, ny, nx, num_fluid_components});
  field_cell.resize({nz, ny, nx, num_field_components});
  field_staggered.resize({nz, ny, nx, num_field_components});
  electron_entropy.resize({nz, ny, nx, 1});
  moment_kinetic.resize({nz, ny, nx, ns, num_moment_components});
  current_kinetic.resize({nz, ny, nx, num_current_components});

  fluid.fill(0);
  field_cell.fill(0);
  field_staggered.fill(0);
  electron_entropy.fill(0);
  moment_kinetic.fill(0);
  current_kinetic.fill(0);

  if (magnetic_grid == MagneticGrid::Corner) {
    history.resize({nz, ny, nx, num_history_components});
    electric_history.resize({nz, ny, nx, num_electric_history * num_vector_components});
  } else {
    history.resize({0, 0, 0, 0});
    electric_history.resize({0, 0, 0, 0});
  }
  history.fill(0);
  history_count = 0;
  electric_history.fill(0);
  electric_history_count = 0;

  // the state is new: a previous workspace would hold scratch of another chunk state
  workspace_.reset();
}

void HybridChunk::allocate_mpi_buffers()
{
  set_mpi_buffer(mpibufvec[BoundaryCopy10], 0, 0, sizeof(float64) * num_fluid_components);
  set_mpi_buffer(mpibufvec[BoundaryCopy6], 0, 0, sizeof(float64) * num_field_components);
  set_mpi_buffer(mpibufvec[BoundaryCopy1], 0, 0, sizeof(float64));
  set_mpi_buffer(mpibufvec[BoundaryCopy9], 0, 0,
                 sizeof(float64) * num_phase_directions * num_phase_branches);
  set_mpi_buffer(mpibufvec[BoundaryMomentAccum], 0, 0,
                 sizeof(float64) * num_species * num_moment_components);
  set_mpi_buffer(mpibufvec[BoundaryMomentCopy], 0, 0,
                 sizeof(float64) * num_species * num_moment_components);
}

bool HybridChunk::exchanges_idle() const
{
  return std::all_of(mpibufvec.begin(), mpibufvec.end(),
                     [](const auto& mpibuf) { return !mpibuf->sendwait && !mpibuf->recvwait; });
}

namespace
{
void validate_rank4_mode(const nix::Array4D<float64>& array, BoundaryMode mode)
{
  int expected = 0;
  switch (mode) {
  case BoundaryCopy10:
    expected = num_fluid_components;
    break;
  case BoundaryCopy6:
    expected = num_field_components;
    break;
  case BoundaryCopy1:
    expected = 1;
    break;
  default:
    throw std::invalid_argument("invalid rank-4 Hybrid boundary mode");
  }
  if (array.shape()[3] != static_cast<size_t>(expected)) {
    throw std::invalid_argument("rank-4 Hybrid boundary component count does not match mode");
  }
}

void validate_rank5_mode(const nix::Array5D<float64>& array, BoundaryMode mode, int num_species)
{
  if (mode == BoundaryCopy9) {
    if (array.shape()[3] != static_cast<size_t>(num_phase_directions) ||
        array.shape()[4] != static_cast<size_t>(num_phase_branches)) {
      throw std::invalid_argument("rank-5 Hybrid boundary shape does not match phase mode");
    }
    return;
  }
  if (mode != BoundaryMomentAccum && mode != BoundaryMomentCopy) {
    throw std::invalid_argument("invalid rank-5 Hybrid boundary mode");
  }
  if (array.shape()[3] != static_cast<size_t>(num_species) ||
      array.shape()[4] != static_cast<size_t>(num_moment_components)) {
    throw std::invalid_argument("rank-5 Hybrid boundary shape does not match moment mode");
  }
}
} // namespace

void HybridChunk::boundary_pack(nix::Array4D<float64>& array, BoundaryMode mode)
{
  validate_rank4_mode(array, mode);
  auto halo = CopyHalo3D<nix::Array4D<float64>, HybridChunk>(array, *this);
  pack_bc_exchange(mpibufvec[mode], halo);
}

void HybridChunk::boundary_unpack(nix::Array4D<float64>& array, BoundaryMode mode)
{
  validate_rank4_mode(array, mode);
  auto halo = CopyHalo3D<nix::Array4D<float64>, HybridChunk>(array, *this);
  unpack_bc_exchange(mpibufvec[mode], halo);
}

void HybridChunk::boundary_begin(nix::Array4D<float64>& array, BoundaryMode mode)
{
  validate_rank4_mode(array, mode);
  auto halo = CopyHalo3D<nix::Array4D<float64>, HybridChunk>(array, *this);
  begin_bc_exchange(mpibufvec[mode], halo);
}

void HybridChunk::boundary_end(nix::Array4D<float64>& array, BoundaryMode mode)
{
  validate_rank4_mode(array, mode);
  auto halo = CopyHalo3D<nix::Array4D<float64>, HybridChunk>(array, *this);
  end_bc_exchange(mpibufvec[mode], halo);
}

void HybridChunk::boundary_pack(nix::Array5D<float64>& array, BoundaryMode mode)
{
  validate_rank5_mode(array, mode, num_species);
  if (mode == BoundaryMomentAccum) {
    auto halo = AccumulateHalo3D<nix::Array5D<float64>, HybridChunk>(array, *this);
    pack_bc_exchange(mpibufvec[mode], halo);
  } else {
    auto halo = CopyHalo3D<nix::Array5D<float64>, HybridChunk>(array, *this);
    pack_bc_exchange(mpibufvec[mode], halo);
  }
}

void HybridChunk::boundary_unpack(nix::Array5D<float64>& array, BoundaryMode mode)
{
  validate_rank5_mode(array, mode, num_species);
  if (mode == BoundaryMomentAccum) {
    auto halo = AccumulateHalo3D<nix::Array5D<float64>, HybridChunk>(array, *this);
    unpack_bc_exchange(mpibufvec[mode], halo);
  } else {
    auto halo = CopyHalo3D<nix::Array5D<float64>, HybridChunk>(array, *this);
    unpack_bc_exchange(mpibufvec[mode], halo);
  }
}

void HybridChunk::boundary_begin(nix::Array5D<float64>& array, BoundaryMode mode)
{
  validate_rank5_mode(array, mode, num_species);
  if (mode == BoundaryMomentAccum) {
    auto halo = AccumulateHalo3D<nix::Array5D<float64>, HybridChunk>(array, *this);
    begin_bc_exchange(mpibufvec[mode], halo);
  } else {
    auto halo = CopyHalo3D<nix::Array5D<float64>, HybridChunk>(array, *this);
    begin_bc_exchange(mpibufvec[mode], halo);
  }
}

void HybridChunk::boundary_end(nix::Array5D<float64>& array, BoundaryMode mode)
{
  validate_rank5_mode(array, mode, num_species);
  if (mode == BoundaryMomentAccum) {
    auto halo = AccumulateHalo3D<nix::Array5D<float64>, HybridChunk>(array, *this);
    end_bc_exchange(mpibufvec[mode], halo);
  } else {
    auto halo = CopyHalo3D<nix::Array5D<float64>, HybridChunk>(array, *this);
    end_bc_exchange(mpibufvec[mode], halo);
  }
}

void HybridChunk::particle_boundary_pack()
{
  auto halo = nix::XtensorHaloParticle3D<HybridChunk>(particles, *this);
  pack_bc_exchange(mpibufvec[BoundaryParticle], halo);
}

void HybridChunk::particle_boundary_unpack()
{
  auto halo = nix::XtensorHaloParticle3D<HybridChunk>(particles, *this);
  unpack_bc_exchange(mpibufvec[BoundaryParticle], halo);
}

void HybridChunk::particle_boundary_begin()
{
  auto halo = nix::XtensorHaloParticle3D<HybridChunk>(particles, *this);
  begin_bc_exchange(mpibufvec[BoundaryParticle], halo);
}

void HybridChunk::particle_boundary_end()
{
  auto halo = nix::XtensorHaloParticle3D<HybridChunk>(particles, *this);
  end_bc_exchange(mpibufvec[BoundaryParticle], halo);
}

bool HybridChunk::particle_boundary_probe(bool wait)
{
  if (!wait) {
    return probe_bc_exchange(mpibufvec[BoundaryParticle]);
  }
  while (!probe_bc_exchange(mpibufvec[BoundaryParticle])) {
  }
  return true;
}

HybridChunk::ParticleDisplacement HybridChunk::get_max_particle_displacement() const
{
  ParticleDisplacement         result;
  const std::array<float64, 3> widths = {zlim[2], ylim[2], xlim[2]};
  const std::array<bool, 3>    active = {has_zdim(), has_ydim(), has_xdim()};

  for (int is = 0; is < static_cast<int>(particles.size()); ++is) {
    const auto& particle = *particles[is];
    for (int ip = 0; ip < particle.Np; ++ip) {
      float64 ratio = 0;
      for (int dim = 0; dim < 3; ++dim) {
        if (active[dim]) {
          const int component = 2 - dim;
          ratio =
              std::max(ratio, std::abs(particle.xu(ip, component) - particle.xv(ip, component)) /
                                  widths[dim]);
        }
      }
      if (ratio > result.ratio) {
        result.ratio    = ratio;
        result.species  = is;
        result.particle = ip;
        std::memcpy(&result.id, &particle.xu(ip, 6), sizeof(result.id));
        for (int dim = 0; dim < 3; ++dim) {
          result.before[dim] = particle.xv(ip, dim);
          result.after[dim]  = particle.xu(ip, dim);
        }
      }
    }
  }
  return result;
}

void HybridChunk::prepare_particle_migration()
{
  set_boundary_particle(particles);
  inject_particle(particles);
  for (auto& particle : particles) {
    particle->count(0, particle->Np - 1, true, order);
  }
}

void HybridChunk::reset_load()
{
  const int num_cells = dims[0] * dims[1] * dims[2];

  load[LoadCell] = option.value("cell_load", 1.0);
  if (option.contains("cell_load_by_chunk")) {
    const auto& cell_load_by_chunk = option.at("cell_load_by_chunk");
    const int   id                 = get_id();
    if (!cell_load_by_chunk.is_array() || id >= static_cast<int>(cell_load_by_chunk.size())) {
      throw std::invalid_argument("cell_load_by_chunk must include every Hybrid chunk");
    }
    load[LoadCell] = cell_load_by_chunk.at(id).get<float64>();
    if (!std::isfinite(load[LoadCell]) || load[LoadCell] < 0) {
      throw std::invalid_argument("cell_load_by_chunk entries must be finite and nonnegative");
    }
  }
  load[LoadParticle] = 0;
  for (const auto& particle : particles) {
    load[LoadParticle] += static_cast<float64>(particle->Np) / num_cells;
  }
}

void HybridChunk::setup(nix::json& config)
{
  const float64 delh = config["delh"].get<float64>();

  option = config.value("option", nix::json::object());
  if (!option.is_object()) {
    option = nix::json::object();
  }
  order           = particle_order;
  num_species     = config.value("Ns", 0);
  light_speed     = config["cc"].get<float64>();
  adiabatic_index = config["gamma"].get<float64>();
  magnetic_grid =
      config.value("scheme", std::string()) == "ab3" ? MagneticGrid::Corner : MagneticGrid::Face;
  if (num_species < 0) {
    throw std::invalid_argument("Hybrid setup requires a nonnegative number of species");
  }
  if (!std::isfinite(delh) || delh <= 0) {
    throw std::invalid_argument("Hybrid setup requires positive finite grid spacing");
  }
  if (!std::isfinite(light_speed) || light_speed <= 0) {
    throw std::invalid_argument("Hybrid setup requires positive finite light speed");
  }
  if (!std::isfinite(adiabatic_index) || adiabatic_index <= 1) {
    throw std::invalid_argument("Hybrid setup requires a finite adiabatic index above one");
  }

  set_boundary_margin(hybrid::boundary_margin);
  set_coordinate(delh, delh, delh);

  allocate();

  particles.resize(num_species);
  for (auto& particle : particles) {
    particle    = std::make_shared<nix::XtensorParticle>(0, *this);
    particle->q = 0;
    particle->m = 0;
  }

  allocate_mpi_buffers();
  reset_load();
}

void HybridChunk::add_corner_magnetic(const nix::Array4D<float64>& potential)
{
  if (magnetic_grid != MagneticGrid::Corner) {
    throw std::logic_error("HybridChunk has no magnetic field at the cell corners");
  }
  const engine::GridSpacing spacing = {delx, dely, delz};
  engine::dispatch_dimensions(has_zdim(), has_ydim(), has_xdim(), [&](auto z, auto y, auto x) {
    using Operator =
        engine::CornerOperator<decltype(z)::value, decltype(y)::value, decltype(x)::value>;
    for (int iz = 0; iz < static_cast<int>(potential.shape()[0]) - Operator::nz; ++iz) {
      for (int iy = 0; iy < static_cast<int>(potential.shape()[1]) - Operator::ny; ++iy) {
        for (int ix = 0; ix < static_cast<int>(potential.shape()[2]) - Operator::nx; ++ix) {
          float64 curl[num_vector_components];
          Operator::curl_at_corner(potential, iz, iy, ix, 0, spacing, curl);
          for (int c = 0; c < num_vector_components; ++c) {
            field_staggered(iz, iy, ix, field_component::magnetic_x + c) += curl[c];
          }
        }
      }
    }
  });
}

namespace
{
using Array4D = nix::Array4D<float64>;
using Array5D = nix::Array5D<float64>;

/// call f(array) with the array of a halo request
template <typename F>
void with_halo_array(HybridChunk& chunk, const HaloRequest& request, F&& f)
{
  std::visit([&](auto accessor) { f(accessor(chunk)); }, request.array);
}
} // namespace

HaloRequest HybridChunk::halo_fluid()
{
  return {"fluid", BoundaryCopy10,
          HaloRequest::Accessor4D{[](HybridChunk& c) -> Array4D& { return c.fluid; }},
          MirrorPolicy::Cell};
}

HaloRequest HybridChunk::halo_field_cell()
{
  return {"field_cell", BoundaryCopy6,
          HaloRequest::Accessor4D{[](HybridChunk& c) -> Array4D& { return c.field_cell; }},
          MirrorPolicy::Cell};
}

HaloRequest HybridChunk::halo_field_staggered()
{
  return {"field_staggered", BoundaryCopy6,
          HaloRequest::Accessor4D{[](HybridChunk& c) -> Array4D& { return c.field_staggered; }},
          MirrorPolicy::StaggeredMagnetic};
}

HaloRequest HybridChunk::halo_electron_entropy()
{
  return {"electron_entropy", BoundaryCopy1,
          HaloRequest::Accessor4D{[](HybridChunk& c) -> Array4D& { return c.electron_entropy; }},
          MirrorPolicy::Cell};
}

HaloRequest HybridChunk::halo_moment()
{
  return {"moment", BoundaryMomentCopy,
          HaloRequest::Accessor5D{[](HybridChunk& c) -> Array5D& { return c.moment_kinetic; }},
          MirrorPolicy::Cell};
}

HaloRequest HybridChunk::halo_moment_accum()
{
  // followed by a copy exchange (halo_moment()), which fills the ghost cells
  return {"moment_accum", BoundaryMomentAccum,
          HaloRequest::Accessor5D{[](HybridChunk& c) -> Array5D& { return c.moment_kinetic; }},
          MirrorPolicy::None};
}

namespace
{
/// strided view slice selecting one layer of dimension dim (0: z, 1: y, 2: x)
xt::xstrided_slice_vector make_layer_slice(int dim, int layer)
{
  xt::xstrided_slice_vector slice(3, xt::all());
  slice[dim] = layer;
  slice.push_back(xt::ellipsis());
  return slice;
}
} // namespace

void HybridChunk::halo_pack(const HaloRequest& request)
{
  with_halo_array(*this, request, [&](auto& array) { boundary_pack(array, request.mode); });
}

void HybridChunk::halo_begin(const HaloRequest& request)
{
  with_halo_array(*this, request, [&](auto& array) { boundary_begin(array, request.mode); });
}

void HybridChunk::halo_end(const HaloRequest& request)
{
  with_halo_array(*this, request, [&](auto& array) { boundary_end(array, request.mode); });
}

void HybridChunk::halo_unpack(const HaloRequest& request)
{
  with_halo_array(*this, request, [&](auto& array) { boundary_unpack(array, request.mode); });
  set_boundary_halo(request);
  // an accumulated halo is followed by a copy exchange (halo_moment()), which fills them
  if (request.mode != BoundaryMomentAccum) {
    with_halo_array(*this, request, [&](auto& array) { fill_inactive_halo(array); });
  }
}

void HybridChunk::set_boundary_halo(const HaloRequest&)
{
}

void HybridChunk::set_boundary_particle(ParticleVec&)
{
}

void HybridChunk::inject_particle(ParticleVec&)
{
}

bool HybridChunk::has_physical_boundary() const
{
  for (int dir = 0; dir < 3; ++dir) {
    if (is_physical_boundary(dir, -1) || is_physical_boundary(dir, +1)) {
      return true;
    }
  }
  return false;
}

bool HybridChunk::is_physical_boundary(int dir, int side) const
{
  const std::array<bool, 3> active = {has_zdim(), has_ydim(), has_xdim()};
  std::array<int, 3>        offset = {0, 0, 0};
  offset[dir]                      = side;
  return active[dir] && get_nb_rank(offset[0], offset[1], offset[2]) == MPI_PROC_NULL;
}

void HybridChunk::set_mirror_boundary(const HaloRequest& request)
{
  // cell-centered values are mirrored about the boundary face; the normal component of the
  // staggered magnetic field lives on the faces and is mirrored about the boundary face, which
  // itself is advanced by the constrained-transport update
  if (request.mirror == MirrorPolicy::None) {
    return;
  }
  if (magnetic_grid == MagneticGrid::Corner) {
    throw std::logic_error("the Hybrid mirror boundary does not support the ab3 scheme");
  }
  const bool staggered = request.mirror == MirrorPolicy::StaggeredMagnetic;

  const int  nb    = boundary_margin;
  const auto lower = std::array<int, 3>{Lbz, Lby, Lbx};
  const auto upper = std::array<int, 3>{Ubz, Uby, Ubx};

  with_halo_array(*this, request, [&](auto& array) {
    const auto copy_layer = [&](int dir, int dst, int src, int component) {
      auto dst_slice = make_layer_slice(dir, dst);
      auto src_slice = make_layer_slice(dir, src);
      if (component >= 0) {
        dst_slice.back() = component;
        src_slice.back() = component;
      }
      auto destination = xt::strided_view(array, dst_slice);
      destination      = xt::strided_view(array, src_slice);
    };

    for (int dir = 0; dir < 3; ++dir) {
      const int normal = field_component::magnetic_z - dir;
      if (is_physical_boundary(dir, -1)) {
        if (staggered) {
          for (int k = 1; k <= nb; ++k) {
            for (int c = field_component::magnetic_x; c <= field_component::magnetic_z; ++c) {
              if (c != normal) {
                copy_layer(dir, lower[dir] - k, lower[dir] + k - 1, c);
              } else if (k < nb) {
                copy_layer(dir, lower[dir] - 1 - k, lower[dir] - 1 + k, c);
              }
            }
          }
        } else {
          for (int k = 1; k <= nb; ++k) {
            copy_layer(dir, lower[dir] - k, lower[dir] + k - 1, -1);
          }
        }
      }
      if (is_physical_boundary(dir, +1)) {
        for (int k = 1; k <= nb; ++k) {
          if (staggered) {
            for (int c = field_component::magnetic_x; c <= field_component::magnetic_z; ++c) {
              copy_layer(dir, upper[dir] + k, c != normal ? upper[dir] - k + 1 : upper[dir] - k, c);
            }
          } else {
            copy_layer(dir, upper[dir] + k, upper[dir] - k + 1, -1);
          }
        }
      }
    }
  });
}

void HybridChunk::set_rotation_boundary(const HaloRequest& request, int axis)
{
  const std::string_view name = request.name;
  if (name == "moment" || name == "moment_accum") {
    throw std::logic_error("the Hybrid rotation wall does not support kinetic species");
  }
  if (axis < 0 || axis >= num_vector_components) {
    throw std::invalid_argument("the axis of the Hybrid rotation wall must be 0, 1 or 2");
  }
  for (int dir = 0; dir < 3; ++dir) {
    if (2 - dir == axis && (is_physical_boundary(dir, -1) || is_physical_boundary(dir, +1))) {
      throw std::invalid_argument("the axis of the Hybrid rotation wall must lie in the wall");
    }
  }
  set_mirror_boundary(request);

  const auto lower = std::array<int, 3>{Lbz, Lby, Lbx};
  const auto upper = std::array<int, 3>{Ubz, Uby, Ubx};

  with_halo_array(*this, request, [&](auto& array) {
    for (int dir = 0; dir < 3; ++dir) {
      // the direction normal to the wall in the order x, y, z
      const int normal = 2 - dir;

      for (int side : {-1, +1}) {
        if (!is_physical_boundary(dir, side)) {
          continue;
        }
        for (int k = 1; k <= boundary_margin; ++k) {
          const int layer = side < 0 ? lower[dir] - k : upper[dir] + k;

          const auto negate = [&](int position, int component) {
            auto slice   = make_layer_slice(dir, position);
            slice.back() = component;
            auto view    = xt::strided_view(array, slice);
            view *= -1.0;
          };
          // reverse the components perpendicular to the axis of the vector starting at first
          const auto rotate = [&](int first) {
            for (int component = 0; component < num_vector_components; ++component) {
              if (component != axis) {
                negate(layer, first + component);
              }
            }
          };

          if (name == "fluid" || name == "work_fluid") {
            rotate(fluid_component::electron_velocity_x);
            rotate(fluid_component::ion_velocity_x);
          } else if (name == "field_cell" || name == "work_field_cell" || name == "push_field") {
            rotate(field_component::electric_x);
            rotate(field_component::magnetic_x);
          } else if (request.mirror == MirrorPolicy::StaggeredMagnetic) {
            // the normal component is on the faces: the lower wall is the face lower - 1, so the
            // ghost faces start one layer further out
            const int face = side < 0 ? layer - 1 : layer;
            if (face >= 0) {
              negate(face, field_component::magnetic_x + normal);
            }
            // the other component perpendicular to the axis
            negate(layer, field_component::magnetic_x + (3 - axis - normal));
          } else if (name == "ohm_moment") {
            rotate(moment_component::momentum_x);
            // the off-diagonal stresses with the direction of the axis
            if (axis != 2) {
              negate(layer, moment_component::stress_xy);
            }
            if (axis != 0) {
              negate(layer, moment_component::stress_yz);
            }
            if (axis != 1) {
              negate(layer, moment_component::stress_zx);
            }
          } else if (name == "phase_cell") {
            // the speeds towards the positive and negative directions swap
            for (int direction = 0; direction < num_vector_components; ++direction) {
              if (direction == axis) {
                continue;
              }
              auto slice   = make_layer_slice(dir, layer);
              slice.back() = direction;
              auto forward = slice;
              forward.push_back(0);
              auto backward = slice;
              backward.push_back(1);
              auto       towards_positive = xt::strided_view(array, forward);
              auto       towards_negative = xt::strided_view(array, backward);
              const auto positive         = xt::eval(towards_positive);
              towards_positive            = towards_negative;
              towards_negative            = positive;
            }
          }
        }
      }
    }
  });
}

template <typename Array>
void HybridChunk::fill_inactive_halo(Array& array)
{
  // A dimension without extent has no neighbors, so the exchange leaves its ghost layers
  // untouched. Copy the interior layer to them, as the legacy periodic boundary does, so that
  // differences along that dimension vanish in every stencil.
  const std::array<bool, 3> inactive = {!has_zdim(), !has_ydim(), !has_xdim()};
  const std::array<int, 3>  interior = {Lbz, Lby, Lbx};
  const auto                stride   = cell_strides(array);
  for (int dim = 0; dim < 3; ++dim) {
    if (!inactive[dim]) {
      continue;
    }
    for (int layer = 0; layer < static_cast<int>(array.shape()[dim]); ++layer) {
      if (layer == interior[dim]) {
        continue;
      }
      int bound[3][2]  = {{0, static_cast<int>(array.shape()[0]) - 1},
                          {0, static_cast<int>(array.shape()[1]) - 1},
                          {0, static_cast<int>(array.shape()[2]) - 1}};
      bound[dim][0]    = layer;
      bound[dim][1]    = layer;
      const auto shift = static_cast<std::ptrdiff_t>(interior[dim] - layer) *
                         static_cast<std::ptrdiff_t>(stride[dim]);
      for_each_cell_row(array, bound, [&](float64* row, size_t count) {
        std::memcpy(row, row + shift, count * sizeof(float64));
      });
    }
  }
}

} // namespace hybrid
