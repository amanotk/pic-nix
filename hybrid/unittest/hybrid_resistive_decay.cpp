// -*- C++ -*-
///
/// @brief Test problem: resistive decay of a magnetic field perturbation
///
/// A plasma at rest with a uniform guide field along z and a perturbation B_y = bw sin(k x), one
/// wavelength across the domain. The current is along the guide field, so that B_y only decays,
/// at the rate eta k^2 / (1 + k^2 d_e^2) with eta the `resistivity` and
/// the electron inertial length d_e; the lost magnetic energy heats the electrons. The ions are a
/// fluid (Ns = 0) or cold kinetic particles on a quiet start (Ns = 1).
///
#include "hybrid/hybrid_application.hpp"
#include "hybrid/hybrid_chunk.hpp"

#include <cmath>
#include <cstring>
#include <memory>

namespace
{
class ResistiveDecayChunk : public hybrid::HybridChunk
{
public:
  using HybridChunk::HybridChunk;

  void setup(nix::json& config) override
  {
    HybridChunk::setup(config);

    const float64 mie = config["mie"].get<float64>();
    const float64 bw  = config["bw"].get<float64>();
    const float64 pe  = config["pe"].get<float64>();
    const float64 k   = nix::math::pi2 / gxlim[2];
    const float64 roi = 1.0;
    const float64 roe = roi / mie;

    namespace fc = hybrid::fluid_component;
    namespace ec = hybrid::field_component;

    for (int iz = 0; iz < static_cast<int>(fluid.shape()[0]); ++iz) {
      for (int iy = 0; iy < static_cast<int>(fluid.shape()[1]); ++iy) {
        for (int ix = 0; ix < static_cast<int>(fluid.shape()[2]); ++ix) {
          const float64 x = xlim[0] + (ix - Lbx + 0.5) * delx;

          for (int c = 0; c < hybrid::num_fluid_components; ++c) {
            fluid(iz, iy, ix, c) = 0;
          }
          fluid(iz, iy, ix, fc::electron_density)  = roe;
          fluid(iz, iy, ix, fc::electron_pressure) = pe;
          if (num_species == 0) {
            fluid(iz, iy, ix, fc::ion_density)  = roi;
            fluid(iz, iy, ix, fc::ion_pressure) = pe;
          }

          // B_y varies along x only: it is at the cell center, also as the face field, and half a
          // cell above it on the corner grid
          const bool corner = magnetic_grid == hybrid::MagneticGrid::Corner;
          for (auto* field : {&field_cell, &field_staggered}) {
            const float64 shift = corner && field == &field_staggered ? 0.5 * delx : 0;
            for (int c = 0; c < hybrid::num_field_components; ++c) {
              (*field)(iz, iy, ix, c) = 0;
            }
            (*field)(iz, iy, ix, ec::magnetic_y) = bw * std::sin(k * (x + shift));
            (*field)(iz, iy, ix, ec::magnetic_z) = 1.0;
          }
        }
      }
    }

    if (num_species == 0) {
      return;
    }

    // cold ions at rest, evenly spaced in every cell along x
    const int   Npc      = config["Npc"].get<int>();
    const int   local_np = Npc * dims[2] * dims[1] * dims[0];
    const int64 id_base  = static_cast<int64>(myid) * local_np;

    particles.clear();
    particles.push_back(std::make_shared<nix::XtensorParticle>(local_np * 2, *this));
    auto& p = *particles.back();
    p.m     = roi / Npc;
    p.q     = hybrid::make_units(config).ion_charge_to_mass() * p.m;
    p.Np    = local_np;

    for (int ip = 0; ip < local_np; ++ip) {
      p.xu(ip, 0) = xlim[0] + (ip + 0.5) * delx / Npc;
      p.xu(ip, 1) = ylim[0] + 0.5 * ylim[2];
      p.xu(ip, 2) = zlim[0] + 0.5 * zlim[2];
      p.xu(ip, 3) = 0;
      p.xu(ip, 4) = 0;
      p.xu(ip, 5) = 0;

      const int64 id = id_base + ip;
      std::memcpy(&p.xu(ip, 6), &id, sizeof(int64));
    }
    p.count(0, p.Np - 1, true, order);
    p.sort();
  }
};

class ResistiveDecayInterface : public hybrid::HybridApplicationInterface
{
public:
  nix::Application::PtrChunk create_chunk(Dims3D dims, Bool3D has_dim, int id) override
  {
    return std::make_unique<ResistiveDecayChunk>(dims, has_dim, id);
  }

  /// the configuration selects the model: a fluid (0) or one kinetic (1) ion species
  int get_species_count(const nix::json& parameter) override
  {
    return parameter.value("Ns", 0);
  }
};
} // namespace

int main(int argc, char** argv)
{
  auto                      interface = std::make_shared<ResistiveDecayInterface>();
  hybrid::HybridApplication app(argc, argv, interface);
  return app.main();
}
