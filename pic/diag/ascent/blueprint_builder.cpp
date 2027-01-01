// -*- C++ -*-
#include "blueprint_builder.hpp"

#include "field_schema.hpp"
#include "nix/xtensor/xtensor_packer3d.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace pic_ascent
{
namespace
{
std::size_t element_count(const std::array<std::size_t, 3>& shape)
{
  return shape[0] * shape[1] * shape[2];
}

std::size_t element_count(const DomainView& view)
{
  return static_cast<std::size_t>(view.local_cell_shape_zyx[0]) *
         static_cast<std::size_t>(view.local_cell_shape_zyx[1]) *
         static_cast<std::size_t>(view.local_cell_shape_zyx[2]);
}

void add_centered_fields(BlueprintPublication& publication, conduit::Node& domain,
                         const DomainView& view, const BlueprintOptions& options)
{
  auto                                      data              = view.source->get_internal_data();
  constexpr std::array<std::string_view, 3> vector_components = {"x", "y", "z"};
  const auto                                count             = element_count(view);

  if (options.electric_field || options.magnetic_field) {
    auto field = nix::XtensorPacker3D::colocate_field(
        data.uf, data, view.active_axes_zyx[0], view.active_axes_zyx[1], view.active_axes_zyx[2]);
    for (std::size_t component = 0; component < 6; component++) {
      const bool selected = component < 3 ? options.electric_field : options.magnetic_field;
      if (!selected) {
        continue;
      }
      std::vector<float64> values;
      values.reserve(count);
      for (std::size_t iz = 0; iz < field.shape(0); iz++) {
        for (std::size_t iy = 0; iy < field.shape(1); iy++) {
          for (std::size_t ix = 0; ix < field.shape(2); ix++) {
            values.push_back(field(iz, iy, ix, component));
          }
        }
      }
      const auto field_name = component < 3 ? "E" : "B";
      publication.add_component(domain, field_name, std::string(vector_components[component % 3]),
                                std::move(values));
    }
  }

  if (!options.mass_current && !options.energy_momentum) {
    return;
  }

  const std::size_t species_count = data.um.shape(3);
  for (std::size_t species = 0; species < species_count; species++) {
    for (std::size_t component = 0; component < moment_components.size(); component++) {
      const bool selected =
          component < mass_current_component_count ? options.mass_current : options.energy_momentum;
      if (!selected) {
        continue;
      }
      std::vector<float64> values;
      values.reserve(count);
      for (int iz = data.Lbz; iz <= data.Ubz; iz++) {
        for (int iy = data.Lby; iy <= data.Uby; iy++) {
          for (int ix = data.Lbx; ix <= data.Ubx; ix++) {
            values.push_back(data.um(iz, iy, ix, species, component));
          }
        }
      }
      const auto field_name =
          nix::AscentPublication::indexed_name("um", static_cast<int>(species)) + "_" +
          std::string(moment_components[component]);
      publication.add_scalar(domain, field_name, std::move(values));
    }
  }
}

void add_raw_arrays(conduit::Node& domain, const DomainView& view)
{
  if (view.uf.shape_zyx != view.uj.shape_zyx) {
    throw std::runtime_error("PIC raw uf and uj shapes do not match");
  }

  if (view.uf.component_count != 6 || view.uj.component_count != 4) {
    throw std::runtime_error("PIC raw uf and uj component counts must be 6 and 4");
  }

  const std::array<conduit::int64, 3> shape = {
      static_cast<conduit::int64>(view.uf.shape_zyx[0]),
      static_cast<conduit::int64>(view.uf.shape_zyx[1]),
      static_cast<conduit::int64>(view.uf.shape_zyx[2]),
  };
  domain["pic/raw/shape"].set(shape.data(), shape.size());
  const auto count = element_count(view.uf.shape_zyx);
  domain["pic/raw/uf"].set_external(view.uf.data,
                                    static_cast<conduit::index_t>(count * view.uf.component_count));
  domain["pic/raw/uj"].set_external(view.uj.data,
                                    static_cast<conduit::index_t>(count * view.uj.component_count));
  domain["pic/neighbors/domain_ids"].set(view.neighbor_domain_ids.data(),
                                         view.neighbor_domain_ids.size());
  domain["pic/neighbors/neighbor_ranks"].set(view.neighbor_ranks.data(),
                                             view.neighbor_ranks.size());
}
} // namespace

void BlueprintBuilder::prepare(PicApplicationInterface& interface, const Options& options)
{
  if (options.mass_current || options.energy_momentum) {
    interface.calculate_moment();
  }
}

BlueprintPublication BlueprintBuilder::build(const std::vector<PicChunk*>& chunks, int cycle,
                                             float64 time, const json& configuration,
                                             const BlueprintOptions& options)
{
  BlueprintPublication publication;
  if (chunks.empty()) {
    return publication;
  }
  if (chunks.front() == nullptr) {
    throw std::invalid_argument("PIC Ascent publication received a null chunk");
  }
  const int boundary_margin = chunks.front()->get_boundary_margin();

  for (auto* chunk : chunks) {
    if (chunk == nullptr) {
      throw std::invalid_argument("PIC Ascent publication received a null chunk");
    }
    if (chunk->get_boundary_margin() != boundary_margin) {
      throw std::invalid_argument("PIC Ascent publication requires a common boundary margin");
    }

    DomainView view(*chunk, cycle, time);
    auto&      domain = publication.add_domain(*chunk, cycle, time);

    add_centered_fields(publication, domain, view, options);
    if (options.raw_fields) {
      add_raw_arrays(domain, view);
    }
    if (options.raw_particles) {
      for (std::size_t species = 0; species < view.particles.size(); species++) {
        const auto& particle = view.particles[species];
        publication.add_particles(domain, static_cast<int>(species), particle.data,
                                  particle.np_active);
      }
    }
  }

  auto& owner = publication.node["domain_" + std::to_string(chunks.front()->get_id())];
  publication.add_metadata(owner, boundary_margin, configuration);

  return publication;
}
} // namespace pic_ascent
