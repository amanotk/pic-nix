// -*- C++ -*-
#include "kinetic.hpp"

#include "workspace.hpp"

#include "engine/filter.hpp"
#include "engine/moment.hpp"
#include "engine/particle.hpp"
#include "engine/resistivity.hpp"

#include <array>
#include <stdexcept>
#include <vector>

namespace hybrid::component
{
namespace
{
/// deposit kinetic moments
void deposit_moment(HybridChunk& chunk)
{
  auto data = chunk.state();
  engine::deposit_moments(data.particles, data.moment_kinetic, data.order);
}

/// one pass of the kinetic moment filter (needs the moment_kinetic halo)
void filter_moment(HybridChunk& chunk)
{
  engine::filter_moments_once(chunk.state().moment_kinetic,
                              chunk.workspace<StageWorkspace>().filter_scratch, chunk.cell_range(),
                              chunk.has_zdim(), chunk.has_ydim(), chunk.has_xdim());
}

/// kinetic charge and current densities from the moments
void compute_current(HybridChunk& chunk)
{
  auto data = chunk.state();
  engine::derive_current(data.particles, data.moment_kinetic, data.current_kinetic);
}

/// field that accelerates the particles of a resistive run, E - eta J, in the interior cells
void compute_push_field(HybridChunk& chunk, StageWorkspace& w, const PushParameters& param)
{
  const auto    range       = chunk.cell_range();
  const auto    stride      = chunk.get_stride();
  const float64 light_speed = chunk.state().light_speed;
  for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
    for (int iy = range.Lby; iy <= range.Uby; ++iy) {
      for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
        float64 electric[num_vector_components];
        engine::resistive_electric(w.work_field_cell, iz, iy, ix, stride, param.spacing,
                                   light_speed, param.eta, electric);
        for (int c = 0; c < num_field_components; ++c) {
          w.push_field(iz, iy, ix, c) = w.work_field_cell(iz, iy, ix, c);
        }
        for (int c = 0; c < num_vector_components; ++c) {
          w.push_field(iz, iy, ix, c) -= electric[c];
        }
      }
    }
  }
}

/// add the periodic halo of the kinetic moments in place (single chunk on a single rank)
void append_periodic_moment(HybridChunk& chunk)
{
  auto data = chunk.state();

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
      std::vector<float64> buffer;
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
                                const std::vector<float64>& buffer) {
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
} // namespace

void update_kinetic_moments(SchemeServices& services, int num_kinetic_species, int filter_passes)
{
  if (num_kinetic_species == 0) {
    return;
  }
  StageProfile::Scope scope(services.profile(), "moment");

  if (services.single_chunk() && !services.chunks().front().has_physical_boundary()) {
    // legacy periodic accumulation for a single chunk
    auto& chunk = services.chunks().front();
    deposit_moment(chunk);
    append_periodic_moment(chunk);
    for (int pass = 0; pass < filter_passes; ++pass) {
      filter_moment(chunk);
      services.exchange_halo({HybridChunk::halo_moment()});
    }
    compute_current(chunk);
    return;
  }

  for (auto& chunk : services.chunks()) {
    deposit_moment(chunk);
  }
  services.exchange_halo({HybridChunk::halo_moment_accum()});
  services.exchange_halo({HybridChunk::halo_moment()});

  for (int pass = 0; pass < filter_passes; ++pass) {
    for (auto& chunk : services.chunks()) {
      filter_moment(chunk);
    }
    services.exchange_halo({HybridChunk::halo_moment()});
  }

  for (auto& chunk : services.chunks()) {
    compute_current(chunk);
  }
}

void advance_particles(SchemeServices& services, const PushParameters& param,
                       int num_kinetic_species, int filter_passes, bool rollback)
{
  // push with the averaged work field, without its resistive part
  const bool resistive = param.eta > 0;
  if (resistive) {
    for (auto& chunk : services.chunks()) {
      compute_push_field(chunk, chunk.workspace<StageWorkspace>(), param);
    }
    services.exchange_halo({StageWorkspace::halo_push_field()});
  }
  {
    StageProfile::Scope scope(services.profile(), "particle_push");
    for (auto& chunk : services.chunks()) {
      auto  data = chunk.state();
      auto& w    = chunk.workspace<StageWorkspace>();
      if (rollback) {
        engine::save_particles(data.particles);
      }
      engine::push_particles(data.particles, resistive ? w.push_field : w.work_field_cell,
                             param.delt, data.light_speed, data.order);
    }
  }

  update_kinetic_moments(services, num_kinetic_species, filter_passes);

  if (rollback) {
    for (auto& chunk : services.chunks()) {
      engine::rollback_particles(chunk.state().particles);
    }
  } else {
    StageProfile::Scope scope(services.profile(), "particle_migrate");
    services.migrate_particles();
  }
}

void advance_particles_once(SchemeServices& services, const PushParameters& param,
                            int num_kinetic_species, int filter_passes)
{
  {
    StageProfile::Scope scope(services.profile(), "particle_push");
    for (auto& chunk : services.chunks()) {
      auto data = chunk.state();
      engine::push_particles(data.particles, chunk.workspace<StageWorkspace>().push_field,
                             param.delt, data.light_speed, data.order);
    }
  }
  update_kinetic_moments(services, num_kinetic_species, filter_passes);

  StageProfile::Scope scope(services.profile(), "particle_migrate");
  services.migrate_particles();
}

void sort_particles(SchemeServices& services)
{
  for (auto& chunk : services.chunks()) {
    for (auto& particle : chunk.state().particles) {
      if (particle->pindex(particle->Ng) != particle->Np) {
        particle->count(0, particle->Np - 1, true, chunk.get_order());
        particle->sort();
      }
    }
  }
}

void require_kinetic_particles(SchemeServices& services)
{
  int64 local_count = 0;
  for (auto& chunk : services.chunks()) {
    for (const auto& particle : chunk.state().particles) {
      local_count += particle->Np;
    }
  }
  if (services.allreduce_sum(local_count) == 0) {
    throw std::invalid_argument("Hybrid application push requires kinetic particles");
  }
}
} // namespace hybrid::component
