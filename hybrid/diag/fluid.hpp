// -*- C++ -*-
#ifndef _HYBRID_FLUID_DIAG_HPP_
#define _HYBRID_FLUID_DIAG_HPP_

#include "hybrid/diag/grid_diag.hpp"

namespace hybrid
{
///
/// Plasma at the cell centers: the electron and ion fluids (`fluid`: density, velocity and
/// pressure of the electrons, then of the ions) and, with kinetic species, their moments
/// (`moment`: for each species the mass density, momentum density and momentum flux). With
/// `decimate`, the velocity of a fluid is averaged with its density as the weight, so that the
/// mass flux and the current are the averages of those of the cells.
///
class FluidDiag : public HybridGridDiag
{
public:
  static constexpr const char* diag_name = "fluid";

protected:
  /// packer of the fluids, averaged over blocks
  class FluidPacker : public HybridPacker
  {
  private:
    int decimate;

  public:
    explicit FluidPacker(int decimate) : decimate(decimate)
    {
    }

    virtual size_t operator()(chunk_data_type data, uint8_t* buffer, int address) override
    {
      if (decimate == 1) {
        return pack_array_raw(data.fluid, data, buffer, address);
      }

      const size_t count = pack_moment(data.fluid, data, decimate, buffer, address);
      if (buffer != nullptr) {
        weight_velocity(data, reinterpret_cast<float64*>(buffer + address));
      }
      return count;
    }

  private:
    /// replace the velocities of average by the mass flux over the density, where there is any
    void weight_velocity(chunk_data_type& data, float64* average)
    {
      namespace fc = fluid_component;

      nix::Array4D<float64> flux = data.fluid;
      for (auto* f = flux.data(); f != flux.data() + flux.size(); f += num_fluid_components) {
        for (int density : {fc::electron_density, fc::ion_density}) {
          for (int c = 1; c <= num_vector_components; ++c) {
            f[density + c] *= f[density];
          }
        }
      }

      const auto [nz, ny, nx, nc] = calc_decimated_size(flux, data, decimate);
      const auto flux_average     = decimate_field(flux, data, nz, ny, nx, nc);
      for (size_t i = 0; i < flux_average.size(); i += num_fluid_components) {
        for (int density : {fc::electron_density, fc::ion_density}) {
          const float64 rho = average[i + density];
          for (int c = 1; c <= num_vector_components && rho > 0; ++c) {
            average[i + density + c] = flux_average.data()[i + density + c] / rho;
          }
        }
      }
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

    write_output(config, diag_name,
                 [&](data_type& data, int decimate, size_t& disp, json& dataset) {
                   write_dataset<FluidPacker>(data, decimate, disp, dataset, "fluid",
                                              "electron and ion fluids",
                                              {static_cast<int>(num_fluid_components)});
                   if (num_species > 0) {
                     write_dataset<ArrayPacker<SelectMoment>>(
                         data, decimate, disp, dataset, "moment", "kinetic moments",
                         {num_species, static_cast<int>(num_moment_components)});
                   }
                 });
  }
};
} // namespace hybrid

#endif
