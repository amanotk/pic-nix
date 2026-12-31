// -*- C++ -*-
#ifndef _HYBRID_CFGPARSER_HPP_
#define _HYBRID_CFGPARSER_HPP_

#include "hybrid.hpp"
#include "hybrid_model.hpp"
#include "nix/cfgparser.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <string>
#include <utility>

namespace hybrid
{
///
/// @brief Configuration parser of the Hybrid code
///
/// An example with a fixed domain gives its length along the longest direction through
/// `domain_length` (see HybridApplicationInterface::get_domain_length). The grid spacing is then
/// `delh = length / max(Nx, Ny, Nz)`, and the configuration must not set `delh` itself. Without a
/// fixed domain (a length of zero), `delh` is read from the configuration as before.
///
/// An example that fixes its number of kinetic species gives it through `species_count` (see
/// HybridApplicationInterface::get_species_count). It becomes `Ns`, which the configuration may
/// then leave out or must set to the same value.
///
/// The model parameters are checked and completed by normalize_parameters() (hybrid_model.hpp):
/// `Ns` defaults to 0 and `model` follows from it.
///
class HybridCfgParser : public nix::CfgParser
{
public:
  using DomainLength = std::function<float64(const nix::json& parameter)>;
  using SpeciesCount = std::function<int(const nix::json& parameter)>;

  explicit HybridCfgParser(DomainLength domain_length = nullptr,
                           SpeciesCount species_count = nullptr)
      : domain_length(std::move(domain_length)), species_count(std::move(species_count))
  {
  }

  bool validate(nix::json& object) override
  {
    if (object["parameter"].is_object() && derive_grid_spacing(object["parameter"]) == false) {
      return false;
    }
    if (object["parameter"].is_object() && set_species_count(object["parameter"]) == false) {
      return false;
    }
    if (object["parameter"].is_object() &&
        normalize_parameters(object["parameter"], std::cerr) == false) {
      return false;
    }
    if (object["parameter"].is_object() && check_decomposition(object["parameter"]) == false) {
      return false;
    }
    return nix::CfgParser::validate(object);
  }

protected:
  DomainLength domain_length;
  SpeciesCount species_count;

  bool set_species_count(nix::json& parameter)
  {
    const int count = species_count ? species_count(parameter) : -1;
    if (count < 0) {
      return true;
    }
    if (parameter.contains("Ns") &&
        (!parameter["Ns"].is_number_integer() || parameter["Ns"].get<int>() != count)) {
      std::cerr << "Configuration sets `Ns` = " << parameter["Ns"].dump() << ", but this example "
                << "has " << count << " kinetic species: leave `Ns` out\n";
      return false;
    }
    parameter["Ns"] = count;
    return true;
  }

  bool derive_grid_spacing(nix::json& parameter)
  {
    const float64 length = domain_length ? domain_length(parameter) : 0;
    if (length == 0) {
      return true;
    }
    if (!std::isfinite(length) || length < 0) {
      std::cerr << "Hybrid domain length must be positive and finite\n";
      return false;
    }
    if (parameter.contains("delh")) {
      std::cerr << "Configuration must not set `delh`: this example derives it from the domain "
                   "length and the number of cells\n";
      return false;
    }

    const int nmax =
        std::max({parameter.value("Nx", 1), parameter.value("Ny", 1), parameter.value("Nz", 1)});
    if (nmax <= 0) {
      std::cerr << "Hybrid number of cells must be positive\n";
      return false;
    }
    parameter["delh"] = length / nmax;
    return true;
  }

  /// each chunk needs at least as many cells as ghost cells along an active direction: one halo
  /// exchange copies the neighbour's interior only, never its own (not yet updated) halo
  bool check_decomposition(const nix::json& parameter)
  {
    const int margin = required_margin(parameter.value("order", default_shape_order));
    for (const char* axis : {"x", "y", "z"}) {
      const auto cells  = parameter.value(std::string("N") + axis, 1);
      const auto chunks = parameter.value(std::string("C") + axis, 1);
      if (cells == 1 && chunks == 1) {
        continue; // ignorable direction
      }
      if (chunks <= 0 || cells < margin * chunks) {
        std::cerr << "Hybrid chunks must have at least " << margin << " cells in each "
                  << "direction: N" << axis << " = " << cells << " with C" << axis << " = "
                  << chunks << " gives fewer\n";
        return false;
      }
    }
    return true;
  }
};
} // namespace hybrid

#endif
