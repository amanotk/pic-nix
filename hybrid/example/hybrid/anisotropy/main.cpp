// -*- C++ -*-
///
/// @brief Ion temperature anisotropy instabilities (firehose, ion cyclotron and mirror)
///
/// Kinetic ions with a bi-Maxwellian distribution (plasma betas betai_para along and betai_perp
/// across the magnetic field) fill a periodic domain with a uniform magnetic field along x, and
/// the electrons are an adiabatic fluid with the plasma beta betae. With betai_para > betai_perp
/// the firehose instability grows from the particle noise; otherwise the ion cyclotron and mirror
/// instabilities do. The default configuration is the one-dimensional parallel firehose, but
/// the setup works on any grid.
///
#include "hybrid/hybrid_application.hpp"
#include "hybrid/hybrid_chunk.hpp"

#include "nix/random.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace
{
class AnisotropyChunk : public hybrid::HybridChunk
{
public:
  using HybridChunk::HybridChunk;

  void setup(nix::json& config) override
  {
    HybridChunk::setup(config);

    // incorporate the chunk ID so that each chunk gets a distinct, reproducible sequence
    const int     random_seed = option.value("random_seed", 42) + 1000 * myid;
    const int     Npc         = config["Npc"].get<int>();
    const float64 mie         = config["mie"].get<float64>();
    const float64 betae       = config["betae"].get<float64>();
    const float64 betai_para  = config["betai_para"].get<float64>();
    const float64 betai_perp  = config["betai_perp"].get<float64>();

    if (num_species != 1) {
      throw std::invalid_argument("Hybrid anisotropy setup requires exactly one kinetic species");
    }
    if (Npc <= 0) {
      throw std::invalid_argument("Hybrid anisotropy Npc must be positive");
    }
    if (!std::isfinite(mie) || mie <= 0 || !std::isfinite(betae) || betae < 0) {
      throw std::invalid_argument(
          "Hybrid anisotropy mie must be positive and betae nonnegative, both finite");
    }
    if (!std::isfinite(betai_para) || betai_para < 0 || !std::isfinite(betai_perp) ||
        betai_perp < 0) {
      throw std::invalid_argument("Hybrid anisotropy ion betas must be finite and nonnegative");
    }

    // unit ion density, and electrons with mass 1 / mie and plasma beta betae
    const float64 b0  = 1.0;
    const float64 roi = 1.0;
    const float64 roe = 1.0 / mie;

    // ion thermal speeds sqrt(T / m) from beta = 2 n T / B0^2
    const float64 vpa = std::sqrt(0.5 * betai_para / roi) * b0;
    const float64 vpe = std::sqrt(0.5 * betai_perp / roi) * b0;
    const float64 pre = 0.5 * betae * b0 * b0;
    // kinetic ions have the charge-to-mass ratio of the units, c / di
    const float64 qmk = hybrid::make_units(config).ion_charge_to_mass();

    // adiabatic electrons with the initial pressure and density
    electron_entropy = pre / std::pow(roe, adiabatic_index);

    //
    // ions: uniform in space, bi-Maxwellian with the magnetic field along x
    //
    const int  local_np = Npc * dims[2] * dims[1] * dims[0];
    const auto id_base  = static_cast<int64>(myid) * local_np;

    std::mt19937_64   mtp(random_seed);
    std::mt19937_64   mtv(random_seed + 1);
    nix::rand_uniform uniform(0.0, 1.0);
    nix::rand_normal  normal(0.0, 1.0);

    particles.clear();
    particles.push_back(std::make_shared<nix::XtensorParticle>(local_np * 2, *this));
    auto& p = *particles.back();
    p.m     = roi / Npc;
    p.q     = qmk * p.m;
    p.Np    = local_np;

    // positions within the chunk extent; get_xrange() and friends are unbounded along a
    // dimension without extent, so that particles never leave the chunk along it
    for (int ip = 0; ip < local_np; ++ip) {
      p.xu(ip, 0) = xlim[0] + uniform(mtp) * xlim[2];
      p.xu(ip, 1) = ylim[0] + uniform(mtp) * ylim[2];
      p.xu(ip, 2) = zlim[0] + uniform(mtp) * zlim[2];

      p.xu(ip, 3) = normal(mtv) * vpa;
      p.xu(ip, 4) = normal(mtv) * vpe;
      p.xu(ip, 5) = normal(mtv) * vpe;

      const int64 id = id_base + ip;
      std::memcpy(&p.xu(ip, 6), &id, sizeof(int64));
    }
    p.count(0, p.Np - 1, true, order);
    p.sort();

    //
    // electron fluid and uniform magnetic field along x; the ion fluid is inactive
    //
    namespace fc = hybrid::fluid_component;
    namespace ec = hybrid::field_component;

    const int nz = static_cast<int>(fluid.shape()[0]);
    const int ny = static_cast<int>(fluid.shape()[1]);
    const int nx = static_cast<int>(fluid.shape()[2]);
    for (int iz = 0; iz < nz; ++iz) {
      for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
          for (int c = 0; c < hybrid::num_fluid_components; ++c) {
            fluid(iz, iy, ix, c) = 0;
          }
          fluid(iz, iy, ix, fc::electron_density)  = roe;
          fluid(iz, iy, ix, fc::electron_pressure) = pre;

          for (int c = 0; c < hybrid::num_field_components; ++c) {
            field_cell(iz, iy, ix, c)      = 0;
            field_staggered(iz, iy, ix, c) = 0;
          }
          field_cell(iz, iy, ix, ec::magnetic_x)      = b0;
          field_staggered(iz, iy, ix, ec::magnetic_x) = b0;
        }
      }
    }
  }
};

class AnisotropyInterface : public hybrid::HybridApplicationInterface
{
public:
  nix::Application::PtrChunk create_chunk(Dims3D dims, Bool3D has_dim, int id) override
  {
    return std::make_unique<AnisotropyChunk>(dims, has_dim, id);
  }

  /// one kinetic ion species
  int get_species_count(const nix::json&) override
  {
    return 1;
  }
};
} // namespace

int main(int argc, char** argv)
{
  auto                      interface = std::make_shared<AnisotropyInterface>();
  hybrid::HybridApplication app(argc, argv, interface);
  return app.main();
}
