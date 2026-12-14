// -*- C++ -*-
#include "hybrid_application.hpp"
#include "hybrid_chunk.hpp"
#include "test_hybrid_data.hpp"

#include "engine/mc2.hpp"
#include "engine/moment.hpp"
#include "nix/cfgparser.hpp"
#include "nix/random.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace
{
// kinetic ions at rest: Ns species, each a Maxwellian of density 1 / Ns and thermal speed vt, in
// the uniform magnetic field along x; the electrons are an adiabatic fluid of pressure betae
class KineticChunk : public hybrid::HybridChunk
{
public:
  using HybridChunk::HybridChunk;

  void setup(nix::json& config) override
  {
    HybridChunk::setup(config);
    set_workspace(hybrid::make_stage_workspace(*this));

    const int     seed  = option.value("random_seed", 42) + 1000 * myid;
    const int     Npc   = config["Npc"].get<int>();
    const float64 mie   = config["mie"].get<float64>();
    const float64 betae = config["betae"].get<float64>();
    const float64 vt    = config["vt"].get<float64>();
    if (num_species <= 0 || Npc <= 0) {
      throw std::invalid_argument("Shared Hybrid state requires kinetic particles");
    }

    const float64 roe = 1.0 / mie;
    const float64 pre = betae;
    const float64 bx  = 1.0;
    electron_entropy  = pre / std::pow(roe, adiabatic_index);

    const float64 mass     = 1.0 / (num_species * Npc);
    const int     local_np = Npc * dims[2] * dims[1] * dims[0];

    std::mt19937_64   mtp(seed);
    std::mt19937_64   mtv(seed + 1);
    nix::rand_uniform uniform(0.0, 1.0);
    nix::rand_normal  normal(0.0, 1.0);

    particles.clear();
    for (int species = 0; species < num_species; ++species) {
      particles.push_back(std::make_shared<nix::XtensorParticle>(local_np * 2, *this));
      auto& p = *particles.back();
      p.q     = light_speed * mass;
      p.m     = mass;
      p.Np    = local_np;
      for (int ip = 0; ip < local_np; ++ip) {
        p.xu(ip, 0)           = xlim[0] + uniform(mtp) * xlim[2];
        p.xu(ip, 1)           = ylim[0] + uniform(mtp) * ylim[2];
        p.xu(ip, 2)           = zlim[0] + uniform(mtp) * zlim[2];
        p.xu(ip, 3)           = normal(mtv) * vt;
        p.xu(ip, 4)           = normal(mtv) * vt;
        p.xu(ip, 5)           = normal(mtv) * vt;
        const std::int64_t id = static_cast<std::int64_t>(myid) * local_np + ip;
        std::memcpy(&p.xu(ip, 6), &id, sizeof(id));
      }
      p.count(0, p.Np - 1, true, order);
      p.sort();
    }

    namespace fc = hybrid::fluid_component;
    namespace ec = hybrid::field_component;
    fluid.fill(0);
    field_cell.fill(0);
    field_staggered.fill(0);
    for (int iz = 0; iz < static_cast<int>(fluid.shape()[0]); ++iz) {
      for (int iy = 0; iy < static_cast<int>(fluid.shape()[1]); ++iy) {
        for (int ix = 0; ix < static_cast<int>(fluid.shape()[2]); ++ix) {
          fluid(iz, iy, ix, fc::electron_density)     = roe;
          fluid(iz, iy, ix, fc::electron_pressure)    = pre;
          field_cell(iz, iy, ix, ec::magnetic_x)      = bx;
          field_staggered(iz, iy, ix, ec::magnetic_x) = bx;
        }
      }
    }
  }
};

class KineticInterface : public hybrid::HybridApplicationInterface
{
public:
  nix::Application::PtrChunk create_chunk(Dims3D dims, Bool3D has_dim, int id) override
  {
    return std::make_unique<KineticChunk>(dims, has_dim, id);
  }
};

class SharedStateApplication final : public hybrid::HybridApplication
{
public:
  using HybridApplication::HybridApplication;

protected:
  void field_stage_completed(const char* stage) override
  {
    for (const auto& chunk_ptr : chunkvec) {
      auto data = hybrid_test::chunk_data(static_cast<hybrid::HybridChunk&>(*chunk_ptr));
      for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
        for (int component = 0; component < hybrid::num_field_components; ++component) {
          const auto reference = data.work_field_cell(data.Lbz, data.Lby, ix, component);
          for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
            for (int iy = data.Lby; iy <= data.Uby; ++iy) {
              if (std::abs(data.work_field_cell(iz, iy, ix, component) - reference) > 1.0e-12) {
                throw std::runtime_error(
                    std::string("Shared Hybrid transverse symmetry fails after ") + stage);
              }
            }
          }
        }
      }
    }
  }

  void setup_chunks() override
  {
    HybridApplication::setup_chunks();
    if (nprocess != 1 || chunkvec.size() != 1) {
      throw std::runtime_error("Shared Hybrid state requires one MPI rank and one chunk");
    }

    auto& chunk = static_cast<hybrid::HybridChunk&>(*chunkvec.front());
    auto  data  = hybrid_test::chunk_data(chunk);

    for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
      for (int iy = data.Lby; iy <= data.Uby; ++iy) {
        for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
          for (int component = 0; component < hybrid::num_field_components; ++component) {
            if (!std::isfinite(data.field_cell(iz, iy, ix, component))) {
              throw std::runtime_error("Shared Hybrid initial field is non-finite");
            }
          }
          for (int component = 0; component < hybrid::num_fluid_components; ++component) {
            if (!std::isfinite(data.fluid(iz, iy, ix, component))) {
              throw std::runtime_error("Shared Hybrid initial fluid is non-finite");
            }
          }
          for (int species = 0; species < data.num_species; ++species) {
            for (int component = 0; component < hybrid::num_moment_components; ++component) {
              if (!std::isfinite(data.moment_kinetic(iz, iy, ix, species, component))) {
                throw std::runtime_error("Shared Hybrid initial moment is non-finite");
              }
            }
          }
        }
      }
    }

    for (int species = 0; species < data.num_species; ++species) {
      auto& particle = *data.particles[species];
      if (particle.Np <= 0) {
        throw std::runtime_error("Shared Hybrid state has no particles for species " +
                                 std::to_string(species));
      }
    }
  }

  void push() override
  {
    HybridApplication::push();
    auto& chunk = static_cast<hybrid::HybridChunk&>(*chunkvec.front());
    auto  data  = hybrid_test::chunk_data(chunk);
    for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
      for (int iy = data.Lby; iy <= data.Uby; ++iy) {
        for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
          for (int component = 0; component < hybrid::num_field_components; ++component) {
            if (!std::isfinite(data.field_cell(iz, iy, ix, component))) {
              throw std::runtime_error("Shared Hybrid post-push field is non-finite");
            }
          }
        }
      }
    }
  }
};
} // namespace

int main(int argc, char** argv)
{
  auto                   interface = std::make_shared<KineticInterface>();
  SharedStateApplication application(argc, argv, interface);
  return application.main();
}
