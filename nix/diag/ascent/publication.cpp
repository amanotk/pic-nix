// -*- C++ -*-
#include "publication.hpp"

#include "nix/particle.hpp"

#include <fmt/format.h>

#include <utility>

namespace nix
{
std::string AscentPublication::indexed_name(const std::string& prefix, int index)
{
  return fmt::format("{}{:02d}", prefix, index);
}

conduit::Node& AscentPublication::add_domain(const Chunk& chunk, int cycle, float64 time)
{
  auto& domain = node["domain_" + std::to_string(chunk.get_id())];

  domain["state/domain_id"] = chunk.get_id();
  domain["state/cycle"]     = cycle;
  domain["state/time"]      = time;

  const auto dims      = chunk.get_dims();
  const int  dimension = static_cast<int>(chunk.has_zdim()) + static_cast<int>(chunk.has_ydim()) +
                        static_cast<int>(chunk.has_xdim());

  auto& coordset         = domain["coordsets/cell_coords"];
  coordset["type"]       = "uniform";
  coordset["dims/i"]     = dims[2] + 1;
  coordset["origin/x"]   = chunk.get_xrange().first;
  coordset["spacing/dx"] = chunk.get_delx();
  if (dimension >= 2) {
    coordset["dims/j"]     = dims[1] + 1;
    coordset["origin/y"]   = chunk.get_yrange().first;
    coordset["spacing/dy"] = chunk.get_dely();
  }
  if (dimension >= 3) {
    coordset["dims/k"]     = dims[0] + 1;
    coordset["origin/z"]   = chunk.get_zrange().first;
    coordset["spacing/dz"] = chunk.get_delz();
  }

  domain["topologies/cell_mesh/type"]     = "uniform";
  domain["topologies/cell_mesh/coordset"] = "cell_coords";

  return domain;
}

conduit::Node& AscentPublication::add_field(conduit::Node& domain, const std::string& name)
{
  auto& field          = domain["fields"][name];
  field["association"] = "element";
  field["topology"]    = "cell_mesh";
  return field;
}

void AscentPublication::add_scalar(conduit::Node& domain, const std::string& name,
                                   std::vector<float64>&& values)
{
  auto& buffer = buffers.emplace_back(std::move(values));
  add_field(domain, name)["values"].set_external(buffer.data(),
                                                 static_cast<conduit::index_t>(buffer.size()));
}

void AscentPublication::add_component(conduit::Node& domain, const std::string& name,
                                      const std::string& component, std::vector<float64>&& values)
{
  auto& buffer = buffers.emplace_back(std::move(values));
  add_field(domain, name)["values"][component].set_external(
      buffer.data(), static_cast<conduit::index_t>(buffer.size()));
}

void AscentPublication::add_particles(conduit::Node& domain, int species, float64* data,
                                      size_t count)
{
  if (data == nullptr || count == 0) {
    return;
  }
  domain["pic/particles"][indexed_name("particle", species)]["xu"].set_external(
      data, static_cast<conduit::index_t>(count * Particle::Nc));
}

void AscentPublication::add_metadata(conduit::Node& domain, int boundary_margin,
                                     const json& configuration)
{
  domain["pic/boundary_margin"] = boundary_margin;
  domain["pic/config"]          = configuration.dump();
}
} // namespace nix
