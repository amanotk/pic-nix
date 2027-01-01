// -*- C++ -*-
#ifndef _PIC_ASCENT_BLUEPRINT_BUILDER_HPP_
#define _PIC_ASCENT_BLUEPRINT_BUILDER_HPP_

#include "domain_view.hpp"
#include "nix/diag/ascent/publication.hpp"
#include "pic/pic_application.hpp"

#include <array>
#include <utility>
#include <vector>

namespace pic_ascent
{
struct BlueprintOptions {
  bool electric_field  = true;
  bool magnetic_field  = true;
  bool mass_current    = true;
  bool energy_momentum = false;
  bool raw_fields      = false;
  bool raw_particles   = false;
};

using BlueprintPublication = nix::AscentPublication;

class BlueprintBuilder
{
public:
  using Options = BlueprintOptions;

  /// keys of the options in the configuration (see nix::AscentDiag)
  static constexpr std::array<std::pair<const char*, bool Options::*>, 6> option_keys = {{
      {"publish_electric_field", &Options::electric_field},
      {"publish_magnetic_field", &Options::magnetic_field},
      {"publish_mass_current", &Options::mass_current},
      {"publish_energy_momentum", &Options::energy_momentum},
      {"publish_raw_fields", &Options::raw_fields},
      {"publish_raw_particles", &Options::raw_particles},
  }};

  /// calculate the moments if they are published
  static void prepare(PicApplicationInterface& interface, const Options& options);

  static BlueprintPublication build(const std::vector<PicChunk*>& chunks, int cycle, float64 time,
                                    const json&             configuration,
                                    const BlueprintOptions& options = {});
};
} // namespace pic_ascent

#endif
