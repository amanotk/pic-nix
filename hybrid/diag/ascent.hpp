// -*- C++ -*-
#ifndef _HYBRID_ASCENT_DIAG_HPP_
#define _HYBRID_ASCENT_DIAG_HPP_

#include "hybrid/hybrid_application.hpp"

#include "hybrid/diag/hybrid_diag.hpp"
#include "hybrid/hybrid_chunk.hpp"

#include "nix/diag/ascent/diagnostic.hpp"

#include <array>
#include <utility>
#include <vector>

namespace hybrid
{
/// published data, with the keys of the configuration in AscentBuilder::option_keys
struct AscentOptions {
  bool electric_field = true;
  bool magnetic_field = true;
  bool fluid          = true;
  bool mass_current   = true;
  bool momentum_flux  = false;
  bool raw_particles  = false;
};

///
/// Conduit tree of the chunks for the `ascent` diagnostic (see nix::AscentDiag), with the accepted
/// state at the cell centers:
///
/// - `E`, `B`: electric and magnetic fields
/// - `ele_den`, `ele_vel`, `ele_pre`, `ion_den`, ...: electron and ion fluids
/// - `umNN_M0`, `umNN_Mx`, ...: mass density and mass flux of the kinetic species NN
/// - `umNN_Txx`, ...: momentum flux of the kinetic species NN
///
/// The names of the fields and of the moments are those of PIC.
///
class AscentBuilder
{
public:
  using Options = AscentOptions;

  static constexpr std::array<std::pair<const char*, bool Options::*>, 6> option_keys = {{
      {"publish_electric_field", &Options::electric_field},
      {"publish_magnetic_field", &Options::magnetic_field},
      {"publish_fluid", &Options::fluid},
      {"publish_mass_current", &Options::mass_current},
      {"publish_momentum_flux", &Options::momentum_flux},
      {"publish_raw_particles", &Options::raw_particles},
  }};

  /// nothing: the accepted state has the moments of the particles
  static void prepare(HybridApplicationInterface&, const Options&)
  {
  }

  static nix::AscentPublication build(const std::vector<HybridChunk*>& chunks, int cycle,
                                      float64 time, const nix::json& configuration,
                                      const Options& options = {});
};

using AscentDiag = nix::AscentDiag<HybridDiag, AscentBuilder>;
} // namespace hybrid

#endif
