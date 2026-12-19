// -*- C++ -*-
#ifndef _HYBRID_FLUID_DIAG_HPP_
#define _HYBRID_FLUID_DIAG_HPP_

#include "hybrid/diag/grid_diag.hpp"

namespace hybrid
{
///
/// Plasma at the cell centers: the electron and ion fluids (`fluid`: density, velocity and
/// pressure of the electrons, then of the ions) and, with kinetic species, their moments
/// (`moment`: for each species the mass density, momentum density and momentum flux)
///
class FluidDiag : public HybridGridDiag
{
public:
  static constexpr const char* diag_name = "fluid";

protected:
  struct SelectFluid {
    auto& operator()(HybridPacker::chunk_data_type& data) const
    {
      return data.fluid;
    }
  };

  struct SelectMoment {
    auto& operator()(HybridPacker::chunk_data_type& data) const
    {
      return data.moment_kinetic;
    }
  };

public:
  FluidDiag(PtrInterface interface) : HybridGridDiag(diag_name, interface)
  {
  }

  void operator()(nix::json& config) override
  {
    const int num_species = interface->get_num_species();

    write_output(config, diag_name, [&](data_type& data, size_t& disp, json& dataset) {
      write_dataset<SelectFluid>(data, disp, dataset, "fluid", "electron and ion fluids",
                                 {static_cast<int>(num_fluid_components)});
      if (num_species > 0) {
        write_dataset<SelectMoment>(data, disp, dataset, "moment", "kinetic moments",
                                    {num_species, static_cast<int>(num_moment_components)});
      }
    });
  }
};
} // namespace hybrid

#endif
