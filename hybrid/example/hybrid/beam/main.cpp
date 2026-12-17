// -*- C++ -*-
///
/// @brief Ion beam in the hybrid model
///
/// Electromagnetic ion beam instability (Amano 2018, Run-2A). Two kinetic ion species fill a
/// periodic domain with a uniform magnetic field along x: a core of density 1 - nb and a beam of
/// density nb, streaming along the field at the relative speed vbeam. Each is a Maxwellian with the
/// plasma beta betac (core) or betab (beam), and the drifts (-nb * vbeam for the core,
/// (1 - nb) * vbeam for the beam) give zero net current in the rest frame of the electrons, an
/// adiabatic fluid with the plasma beta betae.
///
/// With core = "fluid" the core is the charged ion fluid instead (the generalized hybrid model,
/// with the same density, drift and pressure), and only the beam is kinetic.
///
#include "hybrid/hybrid_application.hpp"
#include "hybrid/hybrid_chunk.hpp"

#include "nix/random.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace
{
/// "kinetic" (the default) or "fluid": the core ions as particles or as the ion fluid; anything
/// else gives an empty string, which the setup rejects
std::string core_kind(const nix::json& parameter)
{
  if (!parameter.contains("core")) {
    return "kinetic";
  }
  return parameter["core"].is_string() ? parameter["core"].get<std::string>() : std::string();
}

class BeamChunk : public hybrid::HybridChunk
{
public:
  using HybridChunk::HybridChunk;

  void setup(nix::json& config) override
  {
    HybridChunk::setup(config);

    int random_seed = option.value("random_seed", 42);
    // incorporate chunk ID so each chunk gets a distinct, reproducible sequence
    random_seed += 1000 * myid;
    int     Npc   = config["Npc"].get<int>();
    float64 mie   = config["mie"].get<float64>();
    float64 betae = config["betae"].get<float64>();
    float64 nb    = config["nb"].get<float64>();
    float64 betac = config["betac"].get<float64>();
    float64 vbeam = config["vbeam"].get<float64>();
    float64 betab = config["betab"].get<float64>();

    const std::string core = core_kind(config);
    if (core != "kinetic" && core != "fluid") {
      throw std::invalid_argument("Hybrid beam core must be \"kinetic\" or \"fluid\"");
    }
    const bool fluid_core = core == "fluid";
    if (num_species != (fluid_core ? 1 : 2)) {
      throw std::invalid_argument("Hybrid beam setup has the wrong number of kinetic species");
    }
    if (Npc <= 0) {
      throw std::invalid_argument("Hybrid beam Npc must be positive");
    }
    if (!std::isfinite(mie) || mie <= 0 || !std::isfinite(betae) || betae < 0) {
      throw std::invalid_argument(
          "Hybrid beam mie must be positive and betae nonnegative, both finite");
    }
    if (!std::isfinite(nb) || nb <= 0 || nb >= 1) {
      throw std::invalid_argument(
          "Hybrid beam density fraction must be finite and between zero and one");
    }
    if (!std::isfinite(betac) || betac < 0 || !std::isfinite(betab) || betab < 0) {
      throw std::invalid_argument("Hybrid beam ion betas must be finite and nonnegative");
    }
    if (!std::isfinite(vbeam)) {
      throw std::invalid_argument("Hybrid beam relative speed must be finite");
    }

    const float64 roe = 1.0 / mie;
    const float64 roi = 1.0 - nb;
    const float64 rob = nb;
    const float64 b0  = 1.0;
    const float64 pre = 0.5 * betae * b0 * b0;
    const float64 bx  = 1.0 * b0;

    // thermal speeds sqrt(T / m) from beta = 2 n T / B0^2
    const float64 vtc = std::sqrt(0.5 * betac / roi) * b0;
    const float64 vtb = std::sqrt(0.5 * betab / rob) * b0;

    // kinetic ions have the charge-to-mass ratio of the units, c / di
    const float64 qmk = hybrid::make_units(config).ion_charge_to_mass();

    // adiabatic electrons with the initial pressure and density
    electron_entropy = pre / std::pow(roe, adiabatic_index);

    // the core and the beam; zero net current: (1 - nb) * (-nb * vbeam) + nb * (1 - nb) * vbeam = 0
    const std::array<float64, 2> species_mass  = {roi / Npc, rob / Npc};
    const std::array<float64, 2> species_drift = {-nb * vbeam, (1 - nb) * vbeam};
    const std::array<float64, 2> species_vt    = {vtc, vtb};
    // the kinetic species: the core and the beam, or the beam only with a fluid core
    const int first = fluid_core ? 1 : 0;

    // a fluid core has the density, drift and pressure (n T = betac / 2) of the kinetic one
    const float64 core_density  = fluid_core ? roi : 0;
    const float64 core_velocity = fluid_core ? species_drift[0] : 0;
    const float64 core_pressure = fluid_core ? 0.5 * betac * b0 * b0 : 0;

    const int local_np = Npc * dims[2] * dims[1] * dims[0];

    std::mt19937_64   mtp(random_seed);
    std::mt19937_64   mtv(random_seed + 1);
    nix::rand_uniform uniform(0.0, 1.0);
    nix::rand_normal  normal(0.0, 1.0);

    particles.clear();
    particles.reserve(num_species);

    for (int species = 0; species < num_species; ++species) {
      particles.push_back(std::make_shared<nix::XtensorParticle>(local_np * 2, *this));
      auto& p = *particles.back();
      p.q     = qmk * species_mass[first + species];
      p.m     = species_mass[first + species];
      p.Np    = local_np;

      const float64 drift   = species_drift[first + species];
      const float64 vt      = species_vt[first + species];
      const int64   id_base = static_cast<int64>(myid) * local_np;

      for (int ip = 0; ip < local_np; ++ip) {
        // positions within the chunk extent; get_xrange() and friends are unbounded along a
        // dimension without extent, so that particles never leave the chunk along it
        p.xu(ip, 0) = xlim[0] + uniform(mtp) * xlim[2];
        p.xu(ip, 1) = ylim[0] + uniform(mtp) * ylim[2];
        p.xu(ip, 2) = zlim[0] + uniform(mtp) * zlim[2];

        p.xu(ip, 3) = normal(mtv) * vt + drift;
        p.xu(ip, 4) = normal(mtv) * vt;
        p.xu(ip, 5) = normal(mtv) * vt;

        int64 id = id_base + ip;
        std::memcpy(&p.xu(ip, 6), &id, sizeof(int64));
      }
      p.count(0, p.Np - 1, true, order);
      p.sort();
    }

    for (int iz = 0; iz < static_cast<int>(fluid.shape()[0]); ++iz) {
      for (int iy = 0; iy < static_cast<int>(fluid.shape()[1]); ++iy) {
        for (int ix = 0; ix < static_cast<int>(fluid.shape()[2]); ++ix) {
          fluid(iz, iy, ix, hybrid::fluid_component::electron_density)    = roe;
          fluid(iz, iy, ix, hybrid::fluid_component::electron_velocity_x) = 0;
          fluid(iz, iy, ix, hybrid::fluid_component::electron_velocity_y) = 0;
          fluid(iz, iy, ix, hybrid::fluid_component::electron_velocity_z) = 0;
          fluid(iz, iy, ix, hybrid::fluid_component::electron_pressure)   = pre;
          fluid(iz, iy, ix, hybrid::fluid_component::ion_density)         = core_density;
          fluid(iz, iy, ix, hybrid::fluid_component::ion_velocity_x)      = core_velocity;
          fluid(iz, iy, ix, hybrid::fluid_component::ion_velocity_y)      = 0;
          fluid(iz, iy, ix, hybrid::fluid_component::ion_velocity_z)      = 0;
          fluid(iz, iy, ix, hybrid::fluid_component::ion_pressure)        = core_pressure;

          field_cell(iz, iy, ix, hybrid::field_component::electric_x) = 0;
          field_cell(iz, iy, ix, hybrid::field_component::electric_y) = 0;
          field_cell(iz, iy, ix, hybrid::field_component::electric_z) = 0;
          field_cell(iz, iy, ix, hybrid::field_component::magnetic_x) = bx;
          field_cell(iz, iy, ix, hybrid::field_component::magnetic_y) = 0;
          field_cell(iz, iy, ix, hybrid::field_component::magnetic_z) = 0;

          field_staggered(iz, iy, ix, hybrid::field_component::electric_x) = 0;
          field_staggered(iz, iy, ix, hybrid::field_component::electric_y) = 0;
          field_staggered(iz, iy, ix, hybrid::field_component::electric_z) = 0;
          field_staggered(iz, iy, ix, hybrid::field_component::magnetic_x) = bx;
          field_staggered(iz, iy, ix, hybrid::field_component::magnetic_y) = 0;
          field_staggered(iz, iy, ix, hybrid::field_component::magnetic_z) = 0;
        }
      }
    }
  }
};

class BeamInterface : public hybrid::HybridApplicationInterface
{
public:
  nix::Application::PtrChunk create_chunk(Dims3D dims, Bool3D has_dim, int id) override
  {
    return std::make_unique<BeamChunk>(dims, has_dim, id);
  }

  /// the core and the beam, or the beam only with a fluid core
  int get_species_count(const nix::json& parameter) override
  {
    return core_kind(parameter) == "fluid" ? 1 : 2;
  }
};
} // namespace

int main(int argc, char** argv)
{
  auto                      interface = std::make_shared<BeamInterface>();
  hybrid::HybridApplication app(argc, argv, interface);
  return app.main();
}
