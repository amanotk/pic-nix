// -*- C++ -*-
#include "ascent.hpp"

#include <string>

namespace hybrid
{
namespace
{
constexpr std::array<const char*, num_vector_components> vector_names = {"x", "y", "z"};
constexpr std::array<const char*, num_moment_components> moment_names = {
    "M0", "Mx", "My", "Mz", "Txx", "Tyy", "Tzz", "Txy", "Tyz", "Tzx"};

/// value(iz, iy, ix) of the interior cells of a chunk in the order [z, y, x]
template <typename Function>
std::vector<float64> collect(const CellRange& range, Function&& value)
{
  std::vector<float64> values;
  values.reserve(static_cast<size_t>(range.Ubz - range.Lbz + 1) * (range.Uby - range.Lby + 1) *
                 (range.Ubx - range.Lbx + 1));
  for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
    for (int iy = range.Lby; iy <= range.Uby; ++iy) {
      for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
        values.push_back(value(iz, iy, ix));
      }
    }
  }
  return values;
}
} // namespace

nix::AscentPublication AscentBuilder::build(const std::vector<HybridChunk*>& chunks, int cycle,
                                            float64 time, const nix::json& configuration,
                                            const Options& options)
{
  nix::AscentPublication publication;

  for (auto* chunk : chunks) {
    auto       data   = chunk->state();
    const auto range  = chunk->cell_range();
    auto&      domain = publication.add_domain(*chunk, cycle, time);

    const auto add_scalar = [&](const std::string& name, const nix::Array4D<float64>& array,
                                int component) {
      publication.add_scalar(domain, name, collect(range, [&](int iz, int iy, int ix) {
                               return array(iz, iy, ix, component);
                             }));
    };
    const auto add_vector = [&](const std::string& name, const nix::Array4D<float64>& array,
                                int first) {
      for (int c = 0; c < num_vector_components; ++c) {
        publication.add_component(
            domain, name, vector_names[c],
            collect(range, [&](int iz, int iy, int ix) { return array(iz, iy, ix, first + c); }));
      }
    };

    if (options.electric_field) {
      add_vector("E", data.field_cell, field_component::electric_x);
    }
    if (options.magnetic_field) {
      add_vector("B", data.field_cell, field_component::magnetic_x);
    }
    if (options.fluid) {
      add_scalar("ele_den", data.fluid, fluid_component::electron_density);
      add_vector("ele_vel", data.fluid, fluid_component::electron_velocity_x);
      add_scalar("ele_pre", data.fluid, fluid_component::electron_pressure);
      add_scalar("ion_den", data.fluid, fluid_component::ion_density);
      add_vector("ion_vel", data.fluid, fluid_component::ion_velocity_x);
      add_scalar("ion_pre", data.fluid, fluid_component::ion_pressure);
    }

    for (int species = 0; species < data.num_species; ++species) {
      const std::string prefix = nix::AscentPublication::indexed_name("um", species) + "_";
      for (int c = 0; c < num_moment_components; ++c) {
        if (c < moment_component::stress_xx ? options.mass_current : options.momentum_flux) {
          publication.add_scalar(domain, prefix + moment_names[c],
                                 collect(range, [&](int iz, int iy, int ix) {
                                   return data.moment_kinetic(iz, iy, ix, species, c);
                                 }));
        }
      }
      if (options.raw_particles) {
        auto& particle = *data.particles[species];
        publication.add_particles(domain, species, particle.xu.data(), particle.get_Np_active());
      }
    }

    if (chunk == chunks.front()) {
      publication.add_metadata(domain, chunk->get_boundary_margin(), configuration);
    }
  }

  return publication;
}
} // namespace hybrid
