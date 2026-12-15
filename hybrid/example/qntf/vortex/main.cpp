// -*- C++ -*-
///
/// @brief Orszag-Tang vortex in the quasi-neutral two-fluid model
///
/// Port of the legacy Hybrid3D `fluid/vortex` problem in the x-y plane. The unit square is
/// doubly periodic, and the initial state is the standard Orszag-Tang vortex with density
/// gamma^2, pressure gamma (shared equally by ions and electrons), velocity (-sin 2 pi y,
/// sin 2 pi x) and magnetic field (-sin 2 pi y, sin 4 pi x). The ions are a fluid
/// (Ns = 0), so the application advances the model with the RK3 integrator.
///
#include "hybrid/hybrid_application.hpp"
#include "hybrid/hybrid_chunk.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>

namespace
{
class VortexChunk : public hybrid::HybridChunk
{
public:
  using HybridChunk::HybridChunk;

  void setup(nix::json& config) override
  {
    HybridChunk::setup(config);

    if (num_species != 0) {
      throw std::invalid_argument("Hybrid vortex setup requires no kinetic species (Ns = 0)");
    }
    if (has_zdim() || !has_xdim() || !has_ydim()) {
      throw std::invalid_argument("Hybrid vortex setup requires a grid in the x-y plane");
    }

    // ion mass mi = 1 and electron mass me = mi / mie share the density
    const float64 mie = config["mie"].get<float64>();
    if (!std::isfinite(mie) || mie <= 0) {
      throw std::invalid_argument("Hybrid vortex mie must be positive and finite");
    }
    const float64 mi = 1.0;
    const float64 me = mi / mie;

    // uniform density and pressure
    const float64 gam = adiabatic_index;
    const float64 rho = gam * gam;
    const float64 p   = gam;
    const float64 roe = rho * me / (mi + me);
    const float64 roi = rho * mi / (mi + me);

    // adiabatic electrons with the initial pressure and density
    electron_entropy = 0.5 * p / std::pow(roe, gam);

    // one period across the domain in each direction
    const float64 kx = nix::math::pi2 / gxlim[2];
    const float64 ky = nix::math::pi2 / gylim[2];
    const float64 b0 = 1.0;
    const float64 rc = 1 / light_speed;

    namespace fc = hybrid::fluid_component;
    namespace ec = hybrid::field_component;

    const int nz = static_cast<int>(fluid.shape()[0]);
    const int ny = static_cast<int>(fluid.shape()[1]);
    const int nx = static_cast<int>(fluid.shape()[2]);
    for (int iz = 0; iz < nz; ++iz) {
      for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
          const float64 x    = xlim[0] + (ix - Lbx + 0.5) * delx;
          const float64 y    = ylim[0] + (iy - Lby + 0.5) * dely;
          const float64 phix = kx * x;
          const float64 phiy = ky * y;
          const float64 vx   = -std::sin(phiy);
          const float64 vy   = +std::sin(phix);
          const float64 vz   = 0.0;
          const float64 bx   = -b0 * std::sin(phiy);
          const float64 by   = +b0 * std::sin(2 * phix);
          const float64 bz   = 0.0;

          fluid(iz, iy, ix, fc::electron_density)    = roe;
          fluid(iz, iy, ix, fc::electron_velocity_x) = vx;
          fluid(iz, iy, ix, fc::electron_velocity_y) = vy;
          fluid(iz, iy, ix, fc::electron_velocity_z) = vz;
          fluid(iz, iy, ix, fc::electron_pressure)   = 0.5 * p;
          fluid(iz, iy, ix, fc::ion_density)         = roi;
          fluid(iz, iy, ix, fc::ion_velocity_x)      = vx;
          fluid(iz, iy, ix, fc::ion_velocity_y)      = vy;
          fluid(iz, iy, ix, fc::ion_velocity_z)      = vz;
          fluid(iz, iy, ix, fc::ion_pressure)        = 0.5 * p;

          // ideal MHD electric field E = -v x B / c
          field_cell(iz, iy, ix, ec::electric_x) = -(vy * bz - vz * by) * rc;
          field_cell(iz, iy, ix, ec::electric_y) = -(vz * bx - vx * bz) * rc;
          field_cell(iz, iy, ix, ec::electric_z) = -(vx * by - vy * bx) * rc;
          field_cell(iz, iy, ix, ec::magnetic_x) = bx;
          field_cell(iz, iy, ix, ec::magnetic_y) = by;
          field_cell(iz, iy, ix, ec::magnetic_z) = bz;
        }
      }
    }

    // staggered magnetic field from the cell values (legacy int_c2f); the last layer of the
    // halo is filled by the halo exchange after the setup
    for (int iz = 0; iz < nz; ++iz) {
      for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
          for (int c = ec::electric_x; c <= ec::electric_z; ++c) {
            field_staggered(iz, iy, ix, c) = 0;
          }
          if (ix + 1 < nx) {
            field_staggered(iz, iy, ix, ec::magnetic_x) =
                0.5 * (field_cell(iz, iy, ix, ec::magnetic_x) +
                       field_cell(iz, iy, ix + 1, ec::magnetic_x));
          }
          if (iy + 1 < ny) {
            field_staggered(iz, iy, ix, ec::magnetic_y) =
                0.5 * (field_cell(iz, iy, ix, ec::magnetic_y) +
                       field_cell(iz, iy + 1, ix, ec::magnetic_y));
          }
          field_staggered(iz, iy, ix, ec::magnetic_z) = field_cell(iz, iy, ix, ec::magnetic_z);
        }
      }
    }
  }
};

class VortexInterface : public hybrid::HybridApplicationInterface
{
public:
  nix::Application::PtrChunk create_chunk(Dims3D dims, Bool3D has_dim, int id) override
  {
    return std::make_unique<VortexChunk>(dims, has_dim, id);
  }

  /// no kinetic species
  int get_species_count(const nix::json&) override
  {
    return 0;
  }

  /// the vortex spans the unit square
  float64 get_domain_length(const nix::json&) override
  {
    return 1.0;
  }
};
} // namespace

int main(int argc, char** argv)
{
  auto                      interface = std::make_shared<VortexInterface>();
  hybrid::HybridApplication app(argc, argv, interface);
  return app.main();
}
