// -*- C++ -*-
///
/// @brief Test problem: an entropy wave of the electron fluid in the quasi-neutral two-fluid model
///
/// A density wave oblique to a doubly periodic unit square is carried by a uniform flow along a
/// uniform magnetic field, with uniform electron and ion pressures. It is an exact solution whose
/// electron entropy p_e / n_e^gamma varies in space, so that the run exercises the entropy that
/// the examples keep uniform: its advection, halo exchange and checkpoint.
///
#include "hybrid/hybrid_application.hpp"
#include "hybrid/hybrid_chunk.hpp"

#include <cmath>
#include <memory>

namespace
{
class EntropyWaveChunk : public hybrid::HybridChunk
{
public:
  using HybridChunk::HybridChunk;

  void setup(nix::json& config) override
  {
    HybridChunk::setup(config);

    const float64 mie       = config["mie"].get<float64>();
    const float64 amplitude = config["amplitude"].get<float64>();
    const float64 ux        = config["ux"].get<float64>();
    const float64 uy        = config["uy"].get<float64>();
    const float64 b0        = 1.0;
    const float64 pressure  = 0.5; // of each fluid

    const float64 kx = nix::math::pi2 / gxlim[2];
    const float64 ky = nix::math::pi2 / gylim[2];
    const float64 rc = 1 / light_speed;

    namespace fc = hybrid::fluid_component;
    namespace ec = hybrid::field_component;

    for (int iz = 0; iz < static_cast<int>(fluid.shape()[0]); ++iz) {
      for (int iy = 0; iy < static_cast<int>(fluid.shape()[1]); ++iy) {
        for (int ix = 0; ix < static_cast<int>(fluid.shape()[2]); ++ix) {
          const float64 x   = xlim[0] + (ix - Lbx + 0.5) * delx;
          const float64 y   = ylim[0] + (iy - Lby + 0.5) * dely;
          const float64 rho = 1 + amplitude * std::sin(kx * x + ky * y);

          fluid(iz, iy, ix, fc::electron_density)    = rho / (mie + 1);
          fluid(iz, iy, ix, fc::electron_velocity_x) = ux;
          fluid(iz, iy, ix, fc::electron_velocity_y) = uy;
          fluid(iz, iy, ix, fc::electron_velocity_z) = 0;
          fluid(iz, iy, ix, fc::electron_pressure)   = pressure;
          fluid(iz, iy, ix, fc::ion_density)         = rho * mie / (mie + 1);
          fluid(iz, iy, ix, fc::ion_velocity_x)      = ux;
          fluid(iz, iy, ix, fc::ion_velocity_y)      = uy;
          fluid(iz, iy, ix, fc::ion_velocity_z)      = 0;
          fluid(iz, iy, ix, fc::ion_pressure)        = pressure;

          // uniform field along z and the ideal electric field E = -u x B / c
          for (auto* field : {&field_cell, &field_staggered}) {
            (*field)(iz, iy, ix, ec::electric_x) = -uy * b0 * rc;
            (*field)(iz, iy, ix, ec::electric_y) = +ux * b0 * rc;
            (*field)(iz, iy, ix, ec::electric_z) = 0;
            (*field)(iz, iy, ix, ec::magnetic_x) = 0;
            (*field)(iz, iy, ix, ec::magnetic_y) = 0;
            (*field)(iz, iy, ix, ec::magnetic_z) = b0;
          }
        }
      }
    }
  }
};

class EntropyWaveInterface : public hybrid::HybridApplicationInterface
{
public:
  nix::Application::PtrChunk create_chunk(Dims3D dims, Bool3D has_dim, int id) override
  {
    return std::make_unique<EntropyWaveChunk>(dims, has_dim, id);
  }

  /// no kinetic species
  int get_species_count(const nix::json&) override
  {
    return 0;
  }

  /// the wave spans the unit square
  float64 get_domain_length(const nix::json&) override
  {
    return 1.0;
  }
};
} // namespace

int main(int argc, char** argv)
{
  auto                      interface = std::make_shared<EntropyWaveInterface>();
  hybrid::HybridApplication app(argc, argv, interface);
  return app.main();
}
