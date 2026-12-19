// -*- C++ -*-
///
/// @brief One-dimensional Riemann problem in the quasi-neutral two-fluid model
///
/// Port of the legacy Hybrid3D `fluid/riemann1d` problem along x. The left and right states,
/// both in MHD equilibrium, are separated at x = 0.5 of the unit domain. The x boundaries are
/// mirror (symmetric) boundaries; y and z have no extent. The electrons are cold, so the ions
/// carry the pressure.
///
#include "hybrid/hybrid_application.hpp"
#include "hybrid/hybrid_chunk.hpp"

#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace
{
class RiemannChunk : public hybrid::HybridChunk
{
public:
  using HybridChunk::HybridChunk;

  void setup(nix::json& config) override
  {
    HybridChunk::setup(config);

    if (num_species != 0) {
      throw std::invalid_argument("Hybrid riemann1d setup requires no kinetic species (Ns = 0)");
    }
    if (has_ydim() || has_zdim()) {
      throw std::invalid_argument("Hybrid riemann1d setup requires a one-dimensional grid");
    }

    // state: density, velocity (normal, transverse), pressure, transverse magnetic field
    struct State {
      float64 n;
      float64 un;
      float64 ut;
      float64 p;
      float64 bt;
    };
    const float64 bn    = config["bn"].get<float64>();
    const State   left  = {config["n_l"].get<float64>(), config["un_l"].get<float64>(),
                           config["ut_l"].get<float64>(), config["p_l"].get<float64>(),
                           config["bt_l"].get<float64>()};
    const State   right = {config["n_r"].get<float64>(), config["un_r"].get<float64>(),
                           config["ut_r"].get<float64>(), config["p_r"].get<float64>(),
                           config["bt_r"].get<float64>()};

    // ion mass mi = 1 and electron mass me = mi / mie share the density
    const float64 mie = config["mie"].get<float64>();
    const float64 mi  = 1.0;
    const float64 me  = mi / mie;
    if (!std::isfinite(mie) || mie <= 0) {
      throw std::invalid_argument("Hybrid riemann1d mie must be positive and finite");
    }

    // cold electrons
    electron_entropy = 0;

    namespace fc = hybrid::fluid_component;
    namespace ec = hybrid::field_component;

    const float64 xmid = 0.5 * (gxlim[0] + gxlim[1]);
    const int     nz   = static_cast<int>(fluid.shape()[0]);
    const int     ny   = static_cast<int>(fluid.shape()[1]);
    const int     nx   = static_cast<int>(fluid.shape()[2]);
    for (int iz = 0; iz < nz; ++iz) {
      for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
          const float64 x = xlim[0] + (ix - Lbx + 0.5) * delx;
          const State&  v = x > xmid ? right : left;

          fluid(iz, iy, ix, fc::electron_density)    = v.n * me / (mi + me);
          fluid(iz, iy, ix, fc::electron_velocity_x) = v.un;
          fluid(iz, iy, ix, fc::electron_velocity_y) = v.ut;
          fluid(iz, iy, ix, fc::electron_velocity_z) = 0;
          fluid(iz, iy, ix, fc::electron_pressure)   = 0;
          fluid(iz, iy, ix, fc::ion_density)         = v.n * mi / (mi + me);
          fluid(iz, iy, ix, fc::ion_velocity_x)      = v.un;
          fluid(iz, iy, ix, fc::ion_velocity_y)      = v.ut;
          fluid(iz, iy, ix, fc::ion_velocity_z)      = 0;
          fluid(iz, iy, ix, fc::ion_pressure)        = v.p;

          field_cell(iz, iy, ix, ec::electric_x) = 0;
          field_cell(iz, iy, ix, ec::electric_y) = 0;
          field_cell(iz, iy, ix, ec::electric_z) = 0;
          field_cell(iz, iy, ix, ec::magnetic_x) = bn;
          field_cell(iz, iy, ix, ec::magnetic_y) = v.bt;
          field_cell(iz, iy, ix, ec::magnetic_z) = 0;
        }
      }
    }

    // staggered magnetic field from the cell values (legacy int_c2f); the halo is completed by
    // the exchange and the boundary condition after the setup
    for (int iz = 0; iz < nz; ++iz) {
      for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
          for (int c = ec::electric_x; c <= ec::electric_z; ++c) {
            field_staggered(iz, iy, ix, c) = 0;
          }
          field_staggered(iz, iy, ix, ec::magnetic_x) =
              ix + 1 < nx ? 0.5 * (field_cell(iz, iy, ix, ec::magnetic_x) +
                                   field_cell(iz, iy, ix + 1, ec::magnetic_x))
                          : field_cell(iz, iy, ix, ec::magnetic_x);
          field_staggered(iz, iy, ix, ec::magnetic_y) = field_cell(iz, iy, ix, ec::magnetic_y);
          field_staggered(iz, iy, ix, ec::magnetic_z) = field_cell(iz, iy, ix, ec::magnetic_z);
        }
      }
    }
  }

  void set_boundary_halo(const hybrid::HaloRequest& request) override
  {
    set_mirror_boundary(request);
  }
};

class RiemannInterface : public hybrid::HybridApplicationInterface
{
public:
  nix::Application::PtrChunk create_chunk(Dims3D dims, Bool3D has_dim, int id) override
  {
    return std::make_unique<RiemannChunk>(dims, has_dim, id);
  }

  /// no kinetic species
  int get_species_count(const nix::json&) override
  {
    return 0;
  }

  /// the shock tube spans the unit length along x
  float64 get_domain_length(const nix::json&) override
  {
    return 1.0;
  }
};

class RiemannApplication : public hybrid::HybridApplication
{
public:
  using HybridApplication::HybridApplication;

  std::unique_ptr<nix::ChunkMap> create_chunkmap() override
  {
    auto chunkmap = HybridApplication::create_chunkmap();
    chunkmap->set_periodicity(1, 1, 0); // non-periodic in x
    return chunkmap;
  }
};
} // namespace

int main(int argc, char** argv)
{
  auto               interface = std::make_shared<RiemannInterface>();
  RiemannApplication app(argc, argv, interface);
  return app.main();
}
