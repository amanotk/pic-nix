// -*- C++ -*-
#include "hybrid_chunk.hpp"

#include "hybrid_halo.hpp"

#include "engine/filter.hpp"
#include "engine/mc2.hpp"
#include "engine/moment.hpp"
#include "engine/ohm_bridge.hpp"
#include "engine/ohm_source.hpp"
#include "engine/particle.hpp"

#include "nix/xtensor/xtensor_halo3d.hpp"

#include <xtensor/xstrided_view.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace hybrid
{
HybridChunk::HybridChunk(nix::Dims3D dims, nix::Bool3D has_dim, int id)
    : base_type(dims, has_dim, id), order(particle_order), num_species(0), light_speed(0),
      adiabatic_index(0), electron_entropy(0)
{
  load.resize(NumLoadModes);
  mpibufvec.resize(NumBoundaryModes);
  for (int i = 0; i < NumBoundaryModes; i++) {
    mpibufvec[i]       = std::make_shared<MpiBuffer>();
    mpibufvec[i]->mode = i;
  }
  reset_load();
}

HybridChunk::DataContainer HybridChunk::get_internal_data()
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
          electron_entropy,
          load,
          option,
          eta,
          chi,
          fluid,
          field_cell,
          field_staggered,
          moment_kinetic,
          current_kinetic,
          background_cell,
          background_x_face,
          background_y_face,
          background_z_face,
          particles,
          phase_cell,
          phase_face,
          curl_b,
          ohm_moment,
          resistive_field,
          fluid_flux,
          field_flux,
          work_fluid,
          work_field_cell,
          work_field_staggered,
          solver_left,
          solver_right,
          solver_field_x,
          solver_field_y,
          solver_field_z,
          ohm_source,
          filter_scratch,
          work_conserved};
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

nix::float64 HybridChunk::get_electron_entropy() const
{
  return electron_entropy;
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
  count += nix::memcpy_count(buffer, &electron_entropy, sizeof(electron_entropy), count, 0);

  auto pack_array = [&](auto& array) {
    using value_type = typename std::decay_t<decltype(array)>::value_type;
    count += nix::memcpy_count(buffer, array.data(), array.size() * sizeof(value_type), count, 0);
  };

  pack_array(eta);
  pack_array(chi);
  pack_array(fluid);
  pack_array(field_cell);
  pack_array(field_staggered);
  pack_array(moment_kinetic);
  pack_array(current_kinetic);
  pack_array(background_cell);
  pack_array(background_x_face);
  pack_array(background_y_face);
  pack_array(background_z_face);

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
  count += nix::memcpy_count(&electron_entropy, buffer, sizeof(electron_entropy), 0, count);

  allocate();

  auto unpack_array = [&](auto& array) {
    using value_type = typename std::decay_t<decltype(array)>::value_type;
    count += nix::memcpy_count(array.data(), buffer, array.size() * sizeof(value_type), 0, count);
  };

  unpack_array(eta);
  unpack_array(chi);
  unpack_array(fluid);
  unpack_array(field_cell);
  unpack_array(field_staggered);
  unpack_array(moment_kinetic);
  unpack_array(current_kinetic);
  unpack_array(background_cell);
  unpack_array(background_x_face);
  unpack_array(background_y_face);
  unpack_array(background_z_face);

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

  eta.resize({nz, ny, nx});
  chi.resize({nz, ny, nx});
  fluid.resize({nz, ny, nx, num_fluid_components});
  field_cell.resize({nz, ny, nx, num_field_components});
  field_staggered.resize({nz, ny, nx, num_field_components});
  moment_kinetic.resize({nz, ny, nx, ns, num_moment_components});
  current_kinetic.resize({nz, ny, nx, num_current_components});
  background_cell.resize({nz, ny, nx, num_vector_components});
  background_x_face.resize({nz, ny, nx, num_vector_components});
  background_y_face.resize({nz, ny, nx, num_vector_components});
  background_z_face.resize({nz, ny, nx, num_vector_components});

  phase_cell.resize({nz, ny, nx, num_phase_directions, num_phase_branches});
  phase_face.resize({nz, ny, nx, num_phase_directions, num_phase_branches});
  curl_b.resize({nz, ny, nx, num_vector_components});
  ohm_moment.resize({nz, ny, nx, num_moment_components});
  resistive_field.resize({nz, ny, nx, num_vector_components});

  fluid_flux.resize({nz, ny, nx, num_phase_directions, num_conserved_components});
  field_flux.resize({nz, ny, nx, num_field_components});
  work_fluid.resize({nz, ny, nx, num_fluid_components});
  work_field_cell.resize({nz, ny, nx, num_field_components});
  work_field_staggered.resize({nz, ny, nx, num_field_components});
  solver_left.resize({nz, ny, nx, num_reconstructed_components});
  solver_right.resize({nz, ny, nx, num_reconstructed_components});
  solver_field_x.resize({nz, ny, nx, num_field_components});
  solver_field_y.resize({nz, ny, nx, num_field_components});
  solver_field_z.resize({nz, ny, nx, num_field_components});
  ohm_source.resize({nz, ny, nx, num_ohm_source_components});
  filter_scratch.resize({nz, ny, nx});
  work_conserved.resize({nz, ny, nx, num_conserved_components});

  eta.fill(0);
  chi.fill(0);
  fluid.fill(0);
  field_cell.fill(0);
  field_staggered.fill(0);
  moment_kinetic.fill(0);
  current_kinetic.fill(0);
  background_cell.fill(0);
  background_x_face.fill(0);
  background_y_face.fill(0);
  background_z_face.fill(0);
  phase_cell.fill(0);
  phase_face.fill(0);
  curl_b.fill(0);
  ohm_moment.fill(0);
  resistive_field.fill(0);
  fluid_flux.fill(0);
  field_flux.fill(0);
  work_fluid.fill(0);
  work_field_cell.fill(0);
  work_field_staggered.fill(0);
  solver_left.fill(0);
  solver_right.fill(0);
  solver_field_x.fill(0);
  solver_field_y.fill(0);
  solver_field_z.fill(0);
  ohm_source.fill(0);
  filter_scratch.fill(0);
  work_conserved.fill(0);
}

void HybridChunk::allocate_mpi_buffers()
{
  set_mpi_buffer(mpibufvec[BoundaryCopy10], 0, 0, sizeof(nix::float64) * num_fluid_components);
  set_mpi_buffer(mpibufvec[BoundaryCopy6], 0, 0, sizeof(nix::float64) * num_field_components);
  set_mpi_buffer(mpibufvec[BoundaryCopy3], 0, 0, sizeof(nix::float64) * num_vector_components);
  set_mpi_buffer(mpibufvec[BoundaryCopy9], 0, 0,
                 sizeof(nix::float64) * num_phase_directions * num_phase_branches);
  set_mpi_buffer(mpibufvec[BoundaryMomentAccum], 0, 0,
                 sizeof(nix::float64) * num_species * num_moment_components);
  set_mpi_buffer(mpibufvec[BoundaryMomentCopy], 0, 0,
                 sizeof(nix::float64) * num_species * num_moment_components);
}

bool HybridChunk::exchanges_idle() const
{
  return std::all_of(mpibufvec.begin(), mpibufvec.end(),
                     [](const auto& mpibuf) { return !mpibuf->sendwait && !mpibuf->recvwait; });
}

namespace
{
void validate_rank4_mode(const nix::Array4D<nix::float64>& array, BoundaryMode mode)
{
  int expected = 0;
  switch (mode) {
  case BoundaryCopy10:
    expected = num_fluid_components;
    break;
  case BoundaryCopy6:
    expected = num_field_components;
    break;
  case BoundaryCopy3:
    expected = num_vector_components;
    break;
  default:
    throw std::invalid_argument("invalid rank-4 Hybrid boundary mode");
  }
  if (array.shape()[3] != static_cast<size_t>(expected)) {
    throw std::invalid_argument("rank-4 Hybrid boundary component count does not match mode");
  }
}

void validate_rank5_mode(const nix::Array5D<nix::float64>& array, BoundaryMode mode,
                         int num_species)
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

void HybridChunk::boundary_pack(nix::Array4D<nix::float64>& array, BoundaryMode mode)
{
  validate_rank4_mode(array, mode);
  auto halo = nix::XtensorHaloField3D<HybridChunk>(array, *this);
  pack_bc_exchange(mpibufvec[mode], halo);
}

void HybridChunk::boundary_unpack(nix::Array4D<nix::float64>& array, BoundaryMode mode)
{
  validate_rank4_mode(array, mode);
  auto halo = nix::XtensorHaloField3D<HybridChunk>(array, *this);
  unpack_bc_exchange(mpibufvec[mode], halo);
}

void HybridChunk::boundary_begin(nix::Array4D<nix::float64>& array, BoundaryMode mode)
{
  validate_rank4_mode(array, mode);
  auto halo = nix::XtensorHaloField3D<HybridChunk>(array, *this);
  begin_bc_exchange(mpibufvec[mode], halo);
}

void HybridChunk::boundary_end(nix::Array4D<nix::float64>& array, BoundaryMode mode)
{
  validate_rank4_mode(array, mode);
  auto halo = nix::XtensorHaloField3D<HybridChunk>(array, *this);
  end_bc_exchange(mpibufvec[mode], halo);
}

void HybridChunk::boundary_pack(nix::Array5D<nix::float64>& array, BoundaryMode mode)
{
  validate_rank5_mode(array, mode, num_species);
  if (mode == BoundaryMomentAccum) {
    auto halo = nix::XtensorHaloMoment3D<HybridChunk>(array, *this);
    pack_bc_exchange(mpibufvec[mode], halo);
  } else {
    auto halo = Rank5CopyHalo3D<HybridChunk>(array, *this);
    pack_bc_exchange(mpibufvec[mode], halo);
  }
}

void HybridChunk::boundary_unpack(nix::Array5D<nix::float64>& array, BoundaryMode mode)
{
  validate_rank5_mode(array, mode, num_species);
  if (mode == BoundaryMomentAccum) {
    auto halo = nix::XtensorHaloMoment3D<HybridChunk>(array, *this);
    unpack_bc_exchange(mpibufvec[mode], halo);
  } else {
    auto halo = Rank5CopyHalo3D<HybridChunk>(array, *this);
    unpack_bc_exchange(mpibufvec[mode], halo);
  }
}

void HybridChunk::boundary_begin(nix::Array5D<nix::float64>& array, BoundaryMode mode)
{
  validate_rank5_mode(array, mode, num_species);
  if (mode == BoundaryMomentAccum) {
    auto halo = nix::XtensorHaloMoment3D<HybridChunk>(array, *this);
    begin_bc_exchange(mpibufvec[mode], halo);
  } else {
    auto halo = Rank5CopyHalo3D<HybridChunk>(array, *this);
    begin_bc_exchange(mpibufvec[mode], halo);
  }
}

void HybridChunk::boundary_end(nix::Array5D<nix::float64>& array, BoundaryMode mode)
{
  validate_rank5_mode(array, mode, num_species);
  if (mode == BoundaryMomentAccum) {
    auto halo = nix::XtensorHaloMoment3D<HybridChunk>(array, *this);
    end_bc_exchange(mpibufvec[mode], halo);
  } else {
    auto halo = Rank5CopyHalo3D<HybridChunk>(array, *this);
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
  ParticleDisplacement              result;
  const std::array<nix::float64, 3> widths = {zlim[2], ylim[2], xlim[2]};
  const std::array<bool, 3>         active = {has_zdim(), has_ydim(), has_xdim()};

  for (int is = 0; is < static_cast<int>(particles.size()); ++is) {
    const auto& particle = *particles[is];
    for (int ip = 0; ip < particle.Np; ++ip) {
      nix::float64 ratio = 0;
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
    load[LoadCell] = cell_load_by_chunk.at(id).get<nix::float64>();
    if (!std::isfinite(load[LoadCell]) || load[LoadCell] < 0) {
      throw std::invalid_argument("cell_load_by_chunk entries must be finite and nonnegative");
    }
  }
  load[LoadParticle] = 0;
  for (const auto& particle : particles) {
    load[LoadParticle] += static_cast<nix::float64>(particle->Np) / num_cells;
  }
}

void HybridChunk::setup(nix::json& config)
{
  const nix::float64 delh = config["delh"].get<nix::float64>();

  option = config.value("option", nix::json::object());
  if (!option.is_object()) {
    option = nix::json::object();
  }
  order           = particle_order;
  num_species     = config["Ns"].get<int>();
  light_speed     = config["cc"].get<nix::float64>();
  adiabatic_index = config["gamma"].get<nix::float64>();
  // cold electrons unless the example sets the entropy of its initial state
  electron_entropy = 0;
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

BoundaryMode HybridChunk::get_halo_mode(HaloTarget target)
{
  switch (target) {
  case HaloFluid:
  case HaloOhmMoment:
  case HaloWorkFluid:
    return BoundaryCopy10;
  case HaloFieldCell:
  case HaloFieldStaggered:
  case HaloFieldFlux:
  case HaloWorkFieldCell:
  case HaloWorkFieldStaggered:
    return BoundaryCopy6;
  case HaloMoment:
    return BoundaryMomentCopy;
  case HaloMomentAccum:
    return BoundaryMomentAccum;
  case HaloPhaseCell:
    return BoundaryCopy9;
  }
  throw std::invalid_argument("unknown Hybrid halo target");
}

namespace
{
/// call f(array) with the array of a halo target
template <typename F>
void with_halo_array(HybridChunk::DataContainer& data, HaloTarget target, F&& f)
{
  switch (target) {
  case HaloFluid:
    return f(data.fluid);
  case HaloFieldCell:
    return f(data.field_cell);
  case HaloFieldStaggered:
    return f(data.field_staggered);
  case HaloMoment:
  case HaloMomentAccum:
    return f(data.moment_kinetic);
  case HaloPhaseCell:
    return f(data.phase_cell);
  case HaloFieldFlux:
    return f(data.field_flux);
  case HaloOhmMoment:
    return f(data.ohm_moment);
  case HaloWorkFluid:
    return f(data.work_fluid);
  case HaloWorkFieldCell:
    return f(data.work_field_cell);
  case HaloWorkFieldStaggered:
    return f(data.work_field_staggered);
  }
  throw std::invalid_argument("unknown Hybrid halo target");
}
} // namespace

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

void HybridChunk::halo_pack(HaloTarget target)
{
  auto data = get_internal_data();
  with_halo_array(data, target, [&](auto& array) { boundary_pack(array, get_halo_mode(target)); });
}

void HybridChunk::halo_begin(HaloTarget target)
{
  auto data = get_internal_data();
  with_halo_array(data, target, [&](auto& array) { boundary_begin(array, get_halo_mode(target)); });
}

void HybridChunk::halo_end(HaloTarget target)
{
  auto data = get_internal_data();
  with_halo_array(data, target, [&](auto& array) { boundary_end(array, get_halo_mode(target)); });
}

void HybridChunk::halo_unpack(HaloTarget target)
{
  auto data = get_internal_data();
  with_halo_array(data, target,
                  [&](auto& array) { boundary_unpack(array, get_halo_mode(target)); });
  set_boundary_halo(target);
  // an accumulated halo is followed by a copy exchange (HaloMoment), which fills them
  if (target != HaloMomentAccum) {
    with_halo_array(data, target, [&](auto& array) { fill_inactive_halo(array); });
  }
}

void HybridChunk::set_boundary_halo(HaloTarget)
{
}

bool HybridChunk::is_physical_boundary(int dir, int side) const
{
  const std::array<bool, 3> active = {has_zdim(), has_ydim(), has_xdim()};
  std::array<int, 3>        offset = {0, 0, 0};
  offset[dir]                      = side;
  return active[dir] && get_nb_rank(offset[0], offset[1], offset[2]) == MPI_PROC_NULL;
}

void HybridChunk::set_mirror_boundary(HaloTarget target)
{
  // cell-centered values are mirrored about the boundary face; the normal component of the
  // staggered magnetic field lives on the faces and is mirrored about the boundary face, which
  // itself is advanced by the constrained-transport update
  const bool staggered = target == HaloFieldStaggered || target == HaloWorkFieldStaggered;
  if (target == HaloFieldFlux || target == HaloMomentAccum) {
    return;
  }

  auto       data  = get_internal_data();
  const int  nb    = boundary_margin;
  const auto lower = std::array<int, 3>{Lbz, Lby, Lbx};
  const auto upper = std::array<int, 3>{Ubz, Uby, Ubx};

  with_halo_array(data, target, [&](auto& array) {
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

template <typename Array>
void HybridChunk::fill_inactive_halo(Array& array)
{
  // A dimension without extent has no neighbors, so the exchange leaves its ghost layers
  // untouched. Copy the interior layer to them, as the legacy periodic boundary does, so that
  // differences along that dimension vanish in every stencil.
  const std::array<bool, 3> inactive = {!has_zdim(), !has_ydim(), !has_xdim()};
  const std::array<int, 3>  interior = {Lbz, Lby, Lbx};
  for (int dim = 0; dim < 3; ++dim) {
    if (!inactive[dim]) {
      continue;
    }
    for (int layer = 0; layer < static_cast<int>(array.shape()[dim]); ++layer) {
      if (layer == interior[dim]) {
        continue;
      }
      auto destination = xt::strided_view(array, make_layer_slice(dim, layer));
      auto source      = xt::strided_view(array, make_layer_slice(dim, interior[dim]));
      destination      = source;
    }
  }
}

void HybridChunk::copy_state_to_work()
{
  auto data = get_internal_data();
  for (int iz = 0; iz < static_cast<int>(data.fluid.shape()[0]); ++iz) {
    for (int iy = 0; iy < static_cast<int>(data.fluid.shape()[1]); ++iy) {
      for (int ix = 0; ix < static_cast<int>(data.fluid.shape()[2]); ++ix) {
        for (int comp = 0; comp < num_fluid_components; ++comp) {
          data.work_fluid(iz, iy, ix, comp) = data.fluid(iz, iy, ix, comp);
        }
        for (int comp = 0; comp < num_field_components; ++comp) {
          data.work_field_cell(iz, iy, ix, comp)      = data.field_cell(iz, iy, ix, comp);
          data.work_field_staggered(iz, iy, ix, comp) = data.field_staggered(iz, iy, ix, comp);
        }
      }
    }
  }
}

void HybridChunk::commit_work_to_state()
{
  auto data = get_internal_data();
  for (int iz = 0; iz < static_cast<int>(data.fluid.shape()[0]); ++iz) {
    for (int iy = 0; iy < static_cast<int>(data.fluid.shape()[1]); ++iy) {
      for (int ix = 0; ix < static_cast<int>(data.fluid.shape()[2]); ++ix) {
        for (int c = 0; c < num_fluid_components; ++c) {
          data.fluid(iz, iy, ix, c) = data.work_fluid(iz, iy, ix, c);
        }
        for (int c = 0; c < num_field_components; ++c) {
          data.field_cell(iz, iy, ix, c)      = data.work_field_cell(iz, iy, ix, c);
          data.field_staggered(iz, iy, ix, c) = data.work_field_staggered(iz, iy, ix, c);
        }
      }
    }
  }
}

void HybridChunk::compute_phase_speed_cell(const engine::PhaseSpeedParameters& parameters)
{
  auto data = get_internal_data();
  for (int iz = 0; iz < static_cast<int>(data.phase_cell.shape()[0]); ++iz) {
    for (int iy = 0; iy < static_cast<int>(data.phase_cell.shape()[1]); ++iy) {
      for (int ix = 0; ix < static_cast<int>(data.phase_cell.shape()[2]); ++ix) {
        engine::FluidState  local_fluid = {};
        engine::FieldState  local_field = {};
        engine::VectorState local_bg    = {};
        for (int c = 0; c < num_fluid_components; ++c) {
          local_fluid[c] = data.fluid(iz, iy, ix, c);
        }
        for (int c = 0; c < num_field_components; ++c) {
          local_field[c] = data.field_cell(iz, iy, ix, c);
        }
        for (int c = 0; c < num_vector_components; ++c) {
          local_bg[c] = data.background_cell(iz, iy, ix, c);
        }
        std::vector<engine::KineticPhaseMoment> kinetic_moments;
        kinetic_moments.reserve(static_cast<size_t>(data.num_species));
        for (int species = 0; species < data.num_species; ++species) {
          engine::KineticPhaseMoment kinetic = {};
          for (int c = 0; c < num_moment_components; ++c) {
            kinetic.moment[c] = data.moment_kinetic(iz, iy, ix, species, c);
          }
          kinetic.charge_to_mass = data.particles[species]->q / data.particles[species]->m;
          kinetic_moments.push_back(kinetic);
        }
        const auto phase =
            kinetic_moments.empty()
                ? engine::default_phase_speed(local_fluid, local_field, local_bg, parameters)
                : engine::default_phase_speed(local_fluid, local_field, local_bg, kinetic_moments,
                                              parameters);
        for (int dir = 0; dir < num_phase_directions; ++dir) {
          for (int branch = 0; branch < num_phase_branches; ++branch) {
            data.phase_cell(iz, iy, ix, dir, branch) = phase[3 * dir + branch];
          }
        }
      }
    }
  }
}

void HybridChunk::compute_phase_speed_face()
{
  auto data = get_internal_data();
  // x-direction faces: max of the two adjacent cells
  for (int iz = 0; iz < static_cast<int>(data.phase_face.shape()[0]); ++iz) {
    for (int iy = 0; iy < static_cast<int>(data.phase_face.shape()[1]); ++iy) {
      for (int ix = data.Lbx - 1; ix <= data.Ubx; ++ix) {
        data.phase_face(iz, iy, ix, 0, 0) =
            std::max(data.phase_cell(iz, iy, ix, 0, 0), data.phase_cell(iz, iy, ix + 1, 0, 0));
        data.phase_face(iz, iy, ix, 0, 1) =
            std::max(data.phase_cell(iz, iy, ix, 0, 1), data.phase_cell(iz, iy, ix + 1, 0, 1));
      }
    }
  }
  // y-direction faces
  for (int iz = 0; iz < static_cast<int>(data.phase_face.shape()[0]); ++iz) {
    for (int iy = data.Lby - 1; iy <= data.Uby; ++iy) {
      for (int ix = 0; ix < static_cast<int>(data.phase_face.shape()[2]); ++ix) {
        data.phase_face(iz, iy, ix, 1, 0) =
            std::max(data.phase_cell(iz, iy, ix, 1, 0), data.phase_cell(iz, iy + 1, ix, 1, 0));
        data.phase_face(iz, iy, ix, 1, 1) =
            std::max(data.phase_cell(iz, iy, ix, 1, 1), data.phase_cell(iz, iy + 1, ix, 1, 1));
      }
    }
  }
  // z-direction faces
  for (int iz = data.Lbz - 1; iz <= data.Ubz; ++iz) {
    for (int iy = 0; iy < static_cast<int>(data.phase_face.shape()[1]); ++iy) {
      for (int ix = 0; ix < static_cast<int>(data.phase_face.shape()[2]); ++ix) {
        data.phase_face(iz, iy, ix, 2, 0) =
            std::max(data.phase_cell(iz, iy, ix, 2, 0), data.phase_cell(iz + 1, iy, ix, 2, 0));
        data.phase_face(iz, iy, ix, 2, 1) =
            std::max(data.phase_cell(iz, iy, ix, 2, 1), data.phase_cell(iz + 1, iy, ix, 2, 1));
      }
    }
  }
}

nix::float64 HybridChunk::get_max_courant_number(nix::float64 delt) const
{
  // legacy PhaseSpeed::max_delt: the fastest signal in any direction against the finest spacing
  const nix::float64 delta   = std::min({delx, dely, delz});
  nix::float64       courant = 0;
  for (int iz = Lbz; iz <= Ubz; ++iz) {
    for (int iy = Lby; iy <= Uby; ++iy) {
      for (int ix = Lbx; ix <= Ubx; ++ix) {
        nix::float64 vmax = 0;
        for (int dir = 0; dir < num_phase_directions; ++dir) {
          vmax = std::max({vmax, phase_cell(iz, iy, ix, dir, 0), phase_cell(iz, iy, ix, dir, 1)});
        }
        courant = std::max(courant, delt * vmax / delta);
      }
    }
  }
  return courant;
}

void HybridChunk::compute_mc2_flux(nix::float64 delt, const engine::FluidParameters& parameters)
{
  auto data = get_internal_data();
  engine::compute_mc2_face_fluxes(data, delt, parameters);
  engine::compute_mc2_edge_electric(data);
}

void HybridChunk::advance_magnetic(nix::float64 delt, const engine::GridSpacing& spacing)
{
  auto data = get_internal_data();
  for (int iz = data.Lbz - 1; iz <= data.Ubz; ++iz) {
    for (int iy = data.Lby - 1; iy <= data.Uby; ++iy) {
      for (int ix = data.Lbx - 1; ix <= data.Ubx; ++ix) {
        engine::FieldState baseline = {}, edge = {}, x_minus = {}, y_minus = {}, z_minus = {};
        for (int component = 0; component < num_field_components; ++component) {
          baseline[component] = data.field_staggered(iz, iy, ix, component);
          edge[component]     = data.field_flux(iz, iy, ix, component);
          x_minus[component]  = data.field_flux(iz, iy, ix - 1, component);
          y_minus[component]  = data.field_flux(iz, iy - 1, ix, component);
          z_minus[component]  = data.field_flux(iz - 1, iy, ix, component);
        }
        for (int component = 0; component < num_vector_components; ++component) {
          data.work_field_staggered(iz, iy, ix, component) = edge[component];
        }
        const auto magnetic = engine::constrained_transport_magnetic(
            baseline, edge, x_minus, y_minus, z_minus, spacing, light_speed, delt);
        for (int component = 0; component < num_vector_components; ++component) {
          data.work_field_staggered(iz, iy, ix, field_component::magnetic_x + component) =
              magnetic[component];
        }
      }
    }
  }
}

void HybridChunk::magnetic_face_to_cell()
{
  auto data = get_internal_data();
  for (int iz = data.Lbz - 1; iz <= data.Ubz + 1; ++iz) {
    for (int iy = data.Lby - 1; iy <= data.Uby + 1; ++iy) {
      for (int ix = data.Lbx - 1; ix <= data.Ubx + 1; ++ix) {
        data.work_field_cell(iz, iy, ix, field_component::magnetic_x) =
            engine::magnetic_face_to_cell(
                field_component::magnetic_x,
                data.work_field_staggered(iz, iy, ix, field_component::magnetic_x),
                data.work_field_staggered(iz, iy, ix - 1, field_component::magnetic_x));
        data.work_field_cell(iz, iy, ix, field_component::magnetic_y) =
            engine::magnetic_face_to_cell(
                field_component::magnetic_y,
                data.work_field_staggered(iz, iy, ix, field_component::magnetic_y),
                data.work_field_staggered(iz, iy - 1, ix, field_component::magnetic_y));
        data.work_field_cell(iz, iy, ix, field_component::magnetic_z) =
            engine::magnetic_face_to_cell(
                field_component::magnetic_z,
                data.work_field_staggered(iz, iy, ix, field_component::magnetic_z),
                data.work_field_staggered(iz - 1, iy, ix, field_component::magnetic_z));
      }
    }
  }
}

void HybridChunk::advance_fluid(nix::float64 delt, const engine::FluidParameters& parameters,
                                const engine::GridSpacing& spacing,
                                const engine::FluxSpacing& flux_spacing)
{
  auto data = get_internal_data();

  // c * rot(B) of the work field
  for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
    for (int iy = data.Lby; iy <= data.Uby; ++iy) {
      for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
        engine::FieldState xp = {}, xm = {}, yp = {}, ym = {}, zp = {}, zm = {};
        for (int c = 0; c < num_field_components; ++c) {
          xp[c] = data.work_field_cell(iz, iy, ix + 1, c);
          xm[c] = data.work_field_cell(iz, iy, ix - 1, c);
          yp[c] = data.work_field_cell(iz, iy + 1, ix, c);
          ym[c] = data.work_field_cell(iz, iy - 1, ix, c);
          zp[c] = data.work_field_cell(iz + 1, iy, ix, c);
          zm[c] = data.work_field_cell(iz - 1, iy, ix, c);
        }
        const auto curl = engine::curl_magnetic(xp, xm, yp, ym, zp, zm, spacing, light_speed);
        for (int c = 0; c < num_vector_components; ++c) {
          data.curl_b(iz, iy, ix, c) = curl[c];
        }
      }
    }
  }

  // conservative update from the accepted state, then recover primitive variables
  for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
    for (int iy = data.Lby; iy <= data.Uby; ++iy) {
      for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
        engine::FluidState   local_fluid    = {};
        engine::FieldState   accepted_field = {};
        engine::FieldState   working_field  = {};
        engine::VectorState  bg             = {};
        engine::CurrentState cur            = {};
        for (int c = 0; c < num_fluid_components; ++c) {
          local_fluid[c] = data.fluid(iz, iy, ix, c);
        }
        for (int c = 0; c < num_field_components; ++c) {
          accepted_field[c] = data.field_cell(iz, iy, ix, c);
          working_field[c]  = data.work_field_cell(iz, iy, ix, c);
        }
        for (int c = 0; c < num_vector_components; ++c) {
          bg[c] = data.background_cell(iz, iy, ix, c);
        }
        for (int c = 0; c < num_current_components; ++c) {
          cur[c] = data.current_kinetic(iz, iy, ix, c);
        }

        const auto uc = engine::conservative(local_fluid, accepted_field, parameters);
        const auto rh = engine::fluid_rhs(delt, working_field, cur, bg, parameters);

        engine::ConservedState fx_minus = {}, fx_plus = {}, fy_minus = {}, fy_plus = {},
                               fz_minus = {}, fz_plus = {};
        for (int c = 0; c < num_conserved_components; ++c) {
          fx_minus[c] = data.fluid_flux(iz, iy, ix - 1, 0, c);
          fx_plus[c]  = data.fluid_flux(iz, iy, ix, 0, c);
          fy_minus[c] = data.fluid_flux(iz, iy - 1, ix, 1, c);
          fy_plus[c]  = data.fluid_flux(iz, iy, ix, 1, c);
          fz_minus[c] = data.fluid_flux(iz - 1, iy, ix, 2, c);
          fz_plus[c]  = data.fluid_flux(iz, iy, ix, 2, c);
        }
        const auto vc = engine::advance_conserved_fluid(uc, fx_minus, fx_plus, fy_minus, fy_plus,
                                                        fz_minus, fz_plus, rh, flux_spacing);

        engine::FieldState  work_field = {};
        engine::VectorState curl_vec   = {};
        for (int c = 0; c < num_field_components; ++c) {
          work_field[c] = data.work_field_cell(iz, iy, ix, c);
        }
        for (int c = 0; c < num_vector_components; ++c) {
          curl_vec[c] = data.curl_b(iz, iy, ix, c);
        }
        const auto primitive = engine::primitive(vc, work_field, curl_vec, cur, parameters);
        for (int c = 0; c < num_fluid_components; ++c) {
          data.work_fluid(iz, iy, ix, c) = primitive[c];
        }
      }
    }
  }
}

void HybridChunk::advance_magnetic_rk3(nix::float64 delt, const engine::GridSpacing& spacing,
                                       const engine::Rk3Coefficients& coefficients)
{
  // legacy RK3::push_substep: B = c0 * B(n) + c1 * B + c2 * (-c dt rot E)
  const nix::float64 cdtx = light_speed * delt * (1 / spacing.x);
  const nix::float64 cdty = light_speed * delt * (1 / spacing.y);
  const nix::float64 cdtz = light_speed * delt * (1 / spacing.z);
  const nix::float64 c0   = coefficients.initial;
  const nix::float64 c1   = coefficients.current;
  const nix::float64 c2   = coefficients.increment;

  constexpr int ex = field_component::electric_x;
  constexpr int ey = field_component::electric_y;
  constexpr int ez = field_component::electric_z;
  constexpr int bx = field_component::magnetic_x;
  constexpr int by = field_component::magnetic_y;
  constexpr int bz = field_component::magnetic_z;

  auto& e = field_flux;
  auto& b = work_field_staggered;
  for (int iz = Lbz - 1; iz <= Ubz; ++iz) {
    for (int iy = Lby - 1; iy <= Uby; ++iy) {
      for (int ix = Lbx - 1; ix <= Ubx; ++ix) {
        // edge electric field of the stage
        for (int c = ex; c <= ez; ++c) {
          b(iz, iy, ix, c) = e(iz, iy, ix, c);
        }
        b(iz, iy, ix, bx) = c0 * field_staggered(iz, iy, ix, bx) + c1 * b(iz, iy, ix, bx) +
                            c2 * (-cdty * (e(iz, iy, ix, ez) - e(iz, iy - 1, ix, ez)) +
                                  cdtz * (e(iz, iy, ix, ey) - e(iz - 1, iy, ix, ey)));
        b(iz, iy, ix, by) = c0 * field_staggered(iz, iy, ix, by) + c1 * b(iz, iy, ix, by) +
                            c2 * (-cdtz * (e(iz, iy, ix, ex) - e(iz - 1, iy, ix, ex)) +
                                  cdtx * (e(iz, iy, ix, ez) - e(iz, iy, ix - 1, ez)));
        b(iz, iy, ix, bz) = c0 * field_staggered(iz, iy, ix, bz) + c1 * b(iz, iy, ix, bz) +
                            c2 * (-cdtx * (e(iz, iy, ix, ey) - e(iz, iy, ix - 1, ey)) +
                                  cdty * (e(iz, iy, ix, ex) - e(iz, iy - 1, ix, ex)));
      }
    }
  }
}

void HybridChunk::advance_conserved_rk3(nix::float64                   delt,
                                        const engine::Rk3Coefficients& coefficients,
                                        const engine::FluidParameters& parameters,
                                        const engine::FluxSpacing&     flux_spacing)
{
  auto data = get_internal_data();
  for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
    for (int iy = data.Lby; iy <= data.Uby; ++iy) {
      for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
        engine::FluidState   initial_fluid = {};
        engine::FluidState   stage_fluid   = {};
        engine::FieldState   initial_field = {};
        engine::FieldState   stage_field   = {};
        engine::VectorState  bg            = {};
        engine::CurrentState cur           = {};
        for (int c = 0; c < num_fluid_components; ++c) {
          initial_fluid[c] = data.fluid(iz, iy, ix, c);
          stage_fluid[c]   = data.work_fluid(iz, iy, ix, c);
        }
        for (int c = 0; c < num_field_components; ++c) {
          initial_field[c] = data.field_cell(iz, iy, ix, c);
          stage_field[c]   = data.work_field_cell(iz, iy, ix, c);
        }
        for (int c = 0; c < num_vector_components; ++c) {
          bg[c] = data.background_cell(iz, iy, ix, c);
        }
        for (int c = 0; c < num_current_components; ++c) {
          cur[c] = data.current_kinetic(iz, iy, ix, c);
        }

        engine::ConservedState fx_minus = {}, fx_plus = {}, fy_minus = {}, fy_plus = {},
                               fz_minus = {}, fz_plus = {};
        for (int c = 0; c < num_conserved_components; ++c) {
          fx_minus[c] = data.fluid_flux(iz, iy, ix - 1, 0, c);
          fx_plus[c]  = data.fluid_flux(iz, iy, ix, 0, c);
          fy_minus[c] = data.fluid_flux(iz, iy - 1, ix, 1, c);
          fy_plus[c]  = data.fluid_flux(iz, iy, ix, 1, c);
          fz_minus[c] = data.fluid_flux(iz - 1, iy, ix, 2, c);
          fz_plus[c]  = data.fluid_flux(iz, iy, ix, 2, c);
        }

        const auto u0 = engine::conservative(initial_fluid, initial_field, parameters);
        const auto u1 = engine::conservative(stage_fluid, stage_field, parameters);
        const auto rh = engine::fluid_rhs(delt, stage_field, cur, bg, parameters);
        const auto uc =
            engine::advance_conserved_fluid_rk3(u0, u1, fx_minus, fx_plus, fy_minus, fy_plus,
                                                fz_minus, fz_plus, rh, flux_spacing, coefficients);
        for (int c = 0; c < num_conserved_components; ++c) {
          data.work_conserved(iz, iy, ix, c) = uc[c];
        }
      }
    }
  }
}

void HybridChunk::recover_primitive(const engine::FluidParameters& parameters,
                                    const engine::GridSpacing&     spacing)
{
  auto data = get_internal_data();

  // c * rot(B) of the work field
  for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
    for (int iy = data.Lby; iy <= data.Uby; ++iy) {
      for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
        engine::FieldState xp = {}, xm = {}, yp = {}, ym = {}, zp = {}, zm = {};
        for (int c = 0; c < num_field_components; ++c) {
          xp[c] = data.work_field_cell(iz, iy, ix + 1, c);
          xm[c] = data.work_field_cell(iz, iy, ix - 1, c);
          yp[c] = data.work_field_cell(iz, iy + 1, ix, c);
          ym[c] = data.work_field_cell(iz, iy - 1, ix, c);
          zp[c] = data.work_field_cell(iz + 1, iy, ix, c);
          zm[c] = data.work_field_cell(iz - 1, iy, ix, c);
        }
        const auto curl = engine::curl_magnetic(xp, xm, yp, ym, zp, zm, spacing, light_speed);
        for (int c = 0; c < num_vector_components; ++c) {
          data.curl_b(iz, iy, ix, c) = curl[c];
        }
      }
    }
  }

  for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
    for (int iy = data.Lby; iy <= data.Uby; ++iy) {
      for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
        engine::ConservedState uc         = {};
        engine::FieldState     work_field = {};
        engine::VectorState    curl_vec   = {};
        engine::CurrentState   cur        = {};
        for (int c = 0; c < num_conserved_components; ++c) {
          uc[c] = data.work_conserved(iz, iy, ix, c);
        }
        for (int c = 0; c < num_field_components; ++c) {
          work_field[c] = data.work_field_cell(iz, iy, ix, c);
        }
        for (int c = 0; c < num_vector_components; ++c) {
          curl_vec[c] = data.curl_b(iz, iy, ix, c);
        }
        for (int c = 0; c < num_current_components; ++c) {
          cur[c] = data.current_kinetic(iz, iy, ix, c);
        }
        const auto primitive = engine::primitive(uc, work_field, curl_vec, cur, parameters);
        for (int c = 0; c < num_fluid_components; ++c) {
          data.work_fluid(iz, iy, ix, c) = primitive[c];
        }
      }
    }
  }
}

void HybridChunk::compute_ohm_moment(nix::float64 ion_charge_to_mass,
                                     nix::float64 electron_charge_to_mass)
{
  auto data = get_internal_data();
  data.ohm_moment.fill(0);
  std::vector<nix::float64> kinetic_charge_to_mass;
  kinetic_charge_to_mass.reserve(data.particles.size());
  for (const auto& particle : data.particles) {
    kinetic_charge_to_mass.push_back(particle->q / particle->m);
  }
  for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
    for (int iy = data.Lby; iy <= data.Uby; ++iy) {
      for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
        engine::FluidState wf = {};
        for (int c = 0; c < num_fluid_components; ++c) {
          wf[c] = data.work_fluid(iz, iy, ix, c);
        }
        engine::accumulate_fluid_moment(wf, ion_charge_to_mass, electron_charge_to_mass,
                                        data.ohm_moment, iz, iy, ix);
        engine::accumulate_kinetic_moments(data.moment_kinetic, data.ohm_moment, iz, iy, ix,
                                           kinetic_charge_to_mass);
      }
    }
  }
}

void HybridChunk::compute_ohm_source(const engine::GridSpacing& spacing)
{
  auto data = get_internal_data();
  for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
    for (int iy = data.Lby; iy <= data.Uby; ++iy) {
      for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
        std::array<nix::float64, num_moment_components> mom   = {};
        engine::FieldState                              field = {};
        engine::VectorState                             bg    = {};
        std::array<nix::float64, num_moment_components> pxp = {}, pxm = {}, pyp = {}, pym = {},
                                                        pzp = {}, pzm = {};
        for (int c = 0; c < num_moment_components; ++c) {
          mom[c] = data.ohm_moment(iz, iy, ix, c);
          pxp[c] = data.ohm_moment(iz, iy, ix + 1, c);
          pxm[c] = data.ohm_moment(iz, iy, ix - 1, c);
          pyp[c] = data.ohm_moment(iz, iy + 1, ix, c);
          pym[c] = data.ohm_moment(iz, iy - 1, ix, c);
          pzp[c] = data.ohm_moment(iz + 1, iy, ix, c);
          pzm[c] = data.ohm_moment(iz - 1, iy, ix, c);
        }
        for (int c = 0; c < num_field_components; ++c) {
          field[c] = data.work_field_cell(iz, iy, ix, c);
        }
        for (int c = 0; c < num_vector_components; ++c) {
          bg[c] = data.background_cell(iz, iy, ix, c);
        }
        const auto src =
            engine::construct_ohm_source(mom, field, bg, light_speed, spacing.x, spacing.y,
                                         spacing.z, pxp, pxm, pyp, pym, pzp, pzm);
        for (int c = 0; c < num_ohm_source_components; ++c) {
          data.ohm_source(iz, iy, ix, c) = src[c];
        }
      }
    }
  }
}

void HybridChunk::filter_electric()
{
  auto data = get_internal_data();
  engine::filter_electric_once(data, has_zdim(), has_ydim(), has_xdim());
}

void HybridChunk::average_work_state()
{
  auto data = get_internal_data();
  for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
    for (int iy = data.Lby; iy <= data.Uby; ++iy) {
      for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
        for (int c = 0; c < num_fluid_components; ++c) {
          data.work_fluid(iz, iy, ix, c) =
              0.5 * (data.work_fluid(iz, iy, ix, c) + data.fluid(iz, iy, ix, c));
        }
        for (int c = 0; c < num_field_components; ++c) {
          data.work_field_cell(iz, iy, ix, c) =
              0.5 * (data.work_field_cell(iz, iy, ix, c) + data.field_cell(iz, iy, ix, c));
        }
      }
    }
  }
}

void HybridChunk::push_particle(nix::float64 delt)
{
  auto data = get_internal_data();
  engine::push_particles(data, data.work_field_cell, delt);
}

void HybridChunk::rollback_particle()
{
  auto data = get_internal_data();
  engine::rollback_particles(data);
}

void HybridChunk::deposit_moment()
{
  auto data = get_internal_data();
  engine::deposit_moments(data);
}

void HybridChunk::append_periodic_moment()
{
  auto data = get_internal_data();

  const auto exchange_axis = [&](int axis) {
    const int nb    = data.boundary_margin;
    const int lower = axis == 0 ? data.Lbz : axis == 1 ? data.Lby : data.Lbx;
    const int upper = axis == 0 ? data.Ubz : axis == 1 ? data.Uby : data.Ubx;

    std::array<int, 3> lower_begin = {0, 0, 0};
    std::array<int, 3> lower_end   = {static_cast<int>(data.moment_kinetic.shape()[0]) - 1,
                                      static_cast<int>(data.moment_kinetic.shape()[1]) - 1,
                                      static_cast<int>(data.moment_kinetic.shape()[2]) - 1};
    std::array<int, 3> upper_begin = lower_begin;
    std::array<int, 3> upper_end   = lower_end;
    lower_begin[axis]              = lower - nb;
    lower_end[axis]                = lower + nb - 1;
    upper_begin[axis]              = upper - nb + 1;
    upper_end[axis]                = upper + nb;

    const auto pack = [&](const std::array<int, 3>& begin, const std::array<int, 3>& end) {
      std::vector<nix::float64> buffer;
      buffer.reserve(static_cast<size_t>(end[0] - begin[0] + 1) *
                     static_cast<size_t>(end[1] - begin[1] + 1) *
                     static_cast<size_t>(end[2] - begin[2] + 1) *
                     static_cast<size_t>(data.num_species) * num_moment_components);
      for (int iz = begin[0]; iz <= end[0]; ++iz) {
        for (int iy = begin[1]; iy <= end[1]; ++iy) {
          for (int ix = begin[2]; ix <= end[2]; ++ix) {
            for (int species = 0; species < data.num_species; ++species) {
              for (int component = 0; component < num_moment_components; ++component) {
                buffer.push_back(data.moment_kinetic(iz, iy, ix, species, component));
              }
            }
          }
        }
      }
      return buffer;
    };

    const auto lower_buffer = pack(lower_begin, lower_end);
    const auto upper_buffer = pack(upper_begin, upper_end);
    const auto unpack_add   = [&](const std::array<int, 3>& begin, const std::array<int, 3>& end,
                                const std::vector<nix::float64>& buffer) {
      size_t n = 0;
      for (int iz = begin[0]; iz <= end[0]; ++iz) {
        for (int iy = begin[1]; iy <= end[1]; ++iy) {
          for (int ix = begin[2]; ix <= end[2]; ++ix) {
            for (int species = 0; species < data.num_species; ++species) {
              for (int component = 0; component < num_moment_components; ++component) {
                data.moment_kinetic(iz, iy, ix, species, component) += buffer[n++];
              }
            }
          }
        }
      }
    };

    unpack_add(lower_begin, lower_end, upper_buffer);
    unpack_add(upper_begin, upper_end, lower_buffer);
  };

  exchange_axis(0);
  exchange_axis(1);
  exchange_axis(2);
}

void HybridChunk::filter_moment()
{
  auto data = get_internal_data();
  engine::filter_moments_once(data, has_zdim(), has_ydim(), has_xdim());
}

void HybridChunk::compute_current()
{
  auto data = get_internal_data();
  engine::derive_current(data);
}
} // namespace hybrid
