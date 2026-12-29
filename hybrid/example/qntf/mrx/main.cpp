// -*- C++ -*-
///
/// @brief Magnetic reconnection in the quasi-neutral two-fluid model
///
/// A Harris sheet in the x-y plane, periodic in x, between walls in y,
///
///     B_x = B0 tanh(y / lcs),   n = sech^2(y / lcs) + nbg,   p_s = n T_s,
///
/// with uniform temperatures, T_i + T_e = B0^2 / 2 and T_i / T_e = tie. The plasma of the sheet
/// drifts along z with the diamagnetic velocities, v_i / v_e = -tie, and the background is at rest,
/// so that each fluid is in force balance with E = 0. The perturbation
/// A_z = da cos(2 pi x / Lx) cos(pi y / Ly) starts an X-line at x = 0 (the coordinates are measured
/// from the center of the domain); the electrons carry its current.
///
#include "hybrid/hybrid_application.hpp"
#include "hybrid/hybrid_chunk.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>

namespace
{
class MrxChunk : public hybrid::HybridChunk
{
public:
  using HybridChunk::HybridChunk;

  void setup(nix::json& config) override
  {
    HybridChunk::setup(config);

    if (num_species != 0) {
      throw std::invalid_argument("Hybrid mrx setup requires no kinetic species (Ns = 0)");
    }
    if (has_zdim() || !has_xdim() || !has_ydim()) {
      throw std::invalid_argument("Hybrid mrx setup requires a grid in the x-y plane");
    }

    const float64 mie = config["mie"].get<float64>();
    const float64 tie = config["tie"].get<float64>();
    const float64 nbg = config["nbg"].get<float64>();
    const float64 lcs = config["lcs"].get<float64>();
    const float64 da  = config["da"].get<float64>();
    if (!std::isfinite(mie) || mie <= 0 || !std::isfinite(tie) || tie <= 0) {
      throw std::invalid_argument("Hybrid mrx mie and tie must be positive and finite");
    }
    if (!std::isfinite(nbg) || nbg <= 0 || !std::isfinite(lcs) || lcs <= 0) {
      throw std::invalid_argument("Hybrid mrx nbg and lcs must be positive and finite");
    }
    if (!std::isfinite(da)) {
      throw std::invalid_argument("Hybrid mrx da must be finite");
    }

    // ion mass mi = 1 and electron mass me = mi / mie
    const float64 mi = 1.0;
    const float64 me = mi / mie;
    const float64 b0 = 1.0;
    const float64 di = hybrid::make_units(config).di;
    // temperatures and diamagnetic drift velocities of the sheet
    const float64 ti = 0.5 * b0 * b0 * tie / (1 + tie);
    const float64 te = 0.5 * b0 * b0 / (1 + tie);
    const float64 vi = -2 * ti / b0 * di / lcs;
    const float64 ve = +2 * te / b0 * di / lcs;

    const float64 xcenter = gxlim[0] + 0.5 * gxlim[2];
    const float64 ycenter = gylim[0] + 0.5 * gylim[2];
    const float64 kx      = nix::math::pi2 / gxlim[2];
    const float64 ky      = 0.5 * nix::math::pi2 / gylim[2];

    namespace fc = hybrid::fluid_component;
    namespace ec = hybrid::field_component;

    const int nz = static_cast<int>(fluid.shape()[0]);
    const int ny = static_cast<int>(fluid.shape()[1]);
    const int nx = static_cast<int>(fluid.shape()[2]);
    for (int iz = 0; iz < nz; ++iz) {
      for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
          const float64 x   = xlim[0] + (ix - Lbx + 0.5) * delx - xcenter;
          const float64 y   = ylim[0] + (iy - Lby + 0.5) * dely - ycenter;
          const float64 ch  = std::cosh(y / lcs);
          const float64 ncs = 1 / (ch * ch);
          const float64 n   = ncs + nbg;
          const float64 bx =
              b0 * std::tanh(y / lcs) - da * ky * std::cos(kx * x) * std::sin(ky * y);
          const float64 by = da * kx * std::sin(kx * x) * std::cos(ky * y);
          // curl of the perturbation
          const float64 jz = da * (kx * kx + ky * ky) * std::cos(kx * x) * std::cos(ky * y);

          fluid(iz, iy, ix, fc::electron_density)    = n * me;
          fluid(iz, iy, ix, fc::electron_velocity_x) = 0;
          fluid(iz, iy, ix, fc::electron_velocity_y) = 0;
          fluid(iz, iy, ix, fc::electron_velocity_z) = (ve * ncs - di * jz) / n;
          fluid(iz, iy, ix, fc::electron_pressure)   = n * te;
          fluid(iz, iy, ix, fc::ion_density)         = n * mi;
          fluid(iz, iy, ix, fc::ion_velocity_x)      = 0;
          fluid(iz, iy, ix, fc::ion_velocity_y)      = 0;
          fluid(iz, iy, ix, fc::ion_velocity_z)      = vi * ncs / n;
          fluid(iz, iy, ix, fc::ion_pressure)        = n * ti;

          field_cell(iz, iy, ix, ec::electric_x) = 0;
          field_cell(iz, iy, ix, ec::electric_y) = 0;
          field_cell(iz, iy, ix, ec::electric_z) = 0;
          field_cell(iz, iy, ix, ec::magnetic_x) = bx;
          field_cell(iz, iy, ix, ec::magnetic_y) = by;
          field_cell(iz, iy, ix, ec::magnetic_z) = 0;
        }
      }
    }

    // staggered magnetic field from the cell values; the halo exchange and the wall after the
    // setup fill the ghost layers, except the face on the lower wall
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

  void set_boundary_halo(const hybrid::HaloRequest& request) override
  {
    // rotation about x, the direction of the magnetic field at the walls
    set_rotation_boundary(request, 0);
  }
};

class MrxInterface : public hybrid::HybridApplicationInterface
{
public:
  nix::Application::PtrChunk create_chunk(Dims3D dims, Bool3D has_dim, int id) override
  {
    return std::make_unique<MrxChunk>(dims, has_dim, id);
  }

  /// no kinetic species
  int get_species_count(const nix::json&) override
  {
    return 0;
  }
};

class MrxApplication : public hybrid::HybridApplication
{
public:
  using HybridApplication::HybridApplication;

  std::unique_ptr<nix::ChunkMap> create_chunkmap() override
  {
    auto chunkmap = HybridApplication::create_chunkmap();
    chunkmap->set_periodicity(1, 0, 1); // walls in y
    return chunkmap;
  }
};
} // namespace

int main(int argc, char** argv)
{
  auto           interface = std::make_shared<MrxInterface>();
  MrxApplication app(argc, argv, interface);
  return app.main();
}
