// -*- C++ -*-
#ifndef _NIX_ASCENT_PUBLICATION_HPP_
#define _NIX_ASCENT_PUBLICATION_HPP_

#include "nix/chunk.hpp"
#include "nix/nix.hpp"

#include <conduit.hpp>

#include <deque>
#include <string>
#include <vector>

namespace nix
{
///
/// @brief Conduit tree of the local chunks for Ascent, one Blueprint domain `domain_<ID>` each
///
/// Every domain has the uniform mesh `cell_mesh` of the cells of its chunk without ghost cells. The
/// values of the fields are kept in buffers of this object, and the tree only refers to them, so
/// that the object must live until the actions have been executed.
///
/// The group `pic` of a domain holds the data of PIC-NIX that are not Blueprint fields, in the same
/// layout for every module (see docs/picnix/ascent.md and picnix.ascent in Python).
///
struct AscentPublication {
  conduit::Node                    node;
  std::deque<std::vector<float64>> buffers;

  /// name of a species, such as um00
  static std::string indexed_name(const std::string& prefix, int index);

  /// add the domain of a chunk with its state and mesh
  conduit::Node& add_domain(const Chunk& chunk, int cycle, float64 time);

  /// add a scalar field with one value for each cell in the order [z, y, x]
  void add_scalar(conduit::Node& domain, const std::string& name, std::vector<float64>&& values);

  /// add a component (x, y or z) of a vector field
  void add_component(conduit::Node& domain, const std::string& name, const std::string& component,
                     std::vector<float64>&& values);

  /// add the first count rows [x, y, z, ux, uy, uz, ID] of the particles of a species, which are
  /// not copied; nothing without particles
  static void add_particles(conduit::Node& domain, int species, float64* data, size_t count);

  /// add the data shared by all local domains, which only one of them has
  static void add_metadata(conduit::Node& domain, int boundary_margin, const json& configuration);

private:
  conduit::Node& add_field(conduit::Node& domain, const std::string& name);
};
} // namespace nix

#endif
