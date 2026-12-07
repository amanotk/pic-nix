// -*- C++ -*-
///
/// @brief Propagation of a circularly polarized wave in the quasi-neutral two-fluid model
///
/// Port of the legacy Hybrid3D `fluid/circular` problem. A right-hand polarized whistler/ion
/// cyclotron wave propagates obliquely to the grid in a uniform plasma with the ambient
/// magnetic field along the wave vector. The ions are a fluid (no kinetic species, Ns = 0), so
/// the application advances the model with the RK3 integrator.
///
#include "hybrid/hybrid_application.hpp"
#include "hybrid/hybrid_chunk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace
{
class CircularChunk : public hybrid::HybridChunk
{
public:
  using HybridChunk::HybridChunk;

  /// R-mode frequency of the two-fluid dispersion relation for wavenumber k and mass ratio M
  static nix::float64 get_rmode_frequency(nix::float64 k, nix::float64 M)
  {
    const nix::float64 a = k * k + M + 1;
    const nix::float64 b = -k * k * (M - 1);
    const nix::float64 c = -k * k * M;
    return (-b + std::sqrt(b * b - 4 * a * c)) / (2 * a);
  }

  void setup(nix::json& config) override
  {
    HybridChunk::setup(config);

    const nix::float64 mie  = config["mie"].get<nix::float64>();
    const nix::float64 bp   = config["bp"].get<nix::float64>();
    const nix::float64 beta = config["beta"].get<nix::float64>();

    if (num_species != 0) {
      throw std::invalid_argument("Hybrid circular setup requires no kinetic species (Ns = 0)");
    }
    if (!std::isfinite(mie) || mie <= 0 || !std::isfinite(bp) || !std::isfinite(beta) ||
        beta <= 0) {
      throw std::invalid_argument("Hybrid circular mie and beta must be positive and finite");
    }

    // wave vector: one wavelength across the domain in each active direction
    const nix::float64 xlen = gxlim[2];
    const nix::float64 ylen = gylim[2];
    const nix::float64 zlen = gzlim[2];
    const nix::float64 kx   = has_xdim() ? nix::math::pi2 / xlen : 0;
    const nix::float64 ky   = has_ydim() ? nix::math::pi2 / ylen : 0;
    const nix::float64 kz   = has_zdim() ? nix::math::pi2 / zlen : 0;
    const nix::float64 kk   = std::sqrt(kx * kx + ky * ky + kz * kz);

    // unit vectors: ev1 along the wave vector, ev2 and ev3 perpendicular to it
    using Vector     = std::array<nix::float64, 3>;
    const int  nmax  = std::max({gdims[2], gdims[1], gdims[0]});
    const auto cross = [](const Vector& a, const Vector& b) -> Vector {
      return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    };
    const auto normalize = [](Vector a) {
      const nix::float64 norm = 1 / std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
      return Vector{a[0] * norm, a[1] * norm, a[2] * norm};
    };
    const Vector ev0 = nmax == gdims[2]   ? Vector{0, 0, 1}
                       : nmax == gdims[1] ? Vector{1, 0, 0}
                                          : Vector{0, 1, 0};
    const Vector ev1 = {kx / kk, ky / kk, kz / kk};
    const Vector ev2 = normalize(cross(ev0, ev1));
    const Vector ev3 = normalize(cross(ev1, ev2));

    // ions: mi = 1, qi / mi = c / sqrt(4 pi); electrons: me = mi / mie
    const nix::float64 roi = 1.0;
    const nix::float64 roe = 1.0 / mie;
    const nix::float64 pri = beta / 2;
    const nix::float64 pre = beta / 2;

    // wave amplitudes
    const nix::float64 w0  = get_rmode_frequency(kk, mie);
    const nix::float64 b0  = std::sqrt(nix::math::pi4);
    const nix::float64 b1  = bp * b0;
    const nix::float64 e1  = b1 * w0 / (kk * light_speed);
    const nix::float64 vi1 = bp / kk * w0 / (w0 + 1.0);
    const nix::float64 ve1 = -bp / kk * w0 / (w0 - mie) * mie;

    // adiabatic electrons with the initial pressure and density
    electron_entropy = pre / std::pow(roe, adiabatic_index);

    const auto rotate = [&](const Vector& v) {
      return Vector{ev1[0] * v[0] + ev2[0] * v[1] + ev3[0] * v[2],
                    ev1[1] * v[0] + ev2[1] * v[1] + ev3[1] * v[2],
                    ev1[2] * v[0] + ev2[2] * v[1] + ev3[2] * v[2]};
    };

    namespace fc = hybrid::fluid_component;
    namespace ec = hybrid::field_component;

    const int nz = static_cast<int>(fluid.shape()[0]);
    const int ny = static_cast<int>(fluid.shape()[1]);
    const int nx = static_cast<int>(fluid.shape()[2]);
    for (int iz = 0; iz < nz; ++iz) {
      for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
          const nix::float64 x    = xlim[0] + (ix - Lbx + 0.5) * delx;
          const nix::float64 y    = ylim[0] + (iy - Lby + 0.5) * dely;
          const nix::float64 z    = zlim[0] + (iz - Lbz + 0.5) * delz;
          const nix::float64 phi  = kx * x + ky * y + kz * z;
          const nix::float64 sinp = std::sin(phi);
          const nix::float64 cosp = std::cos(phi);

          const auto ve = rotate({0.0, -ve1 * cosp, +ve1 * sinp});
          const auto vi = rotate({0.0, -vi1 * cosp, +vi1 * sinp});
          const auto ee = rotate({0.0, -e1 * sinp, +e1 * cosp});
          const auto bb = rotate({b0, +b1 * cosp, -b1 * sinp});

          fluid(iz, iy, ix, fc::electron_density)    = roe;
          fluid(iz, iy, ix, fc::electron_velocity_x) = ve[0];
          fluid(iz, iy, ix, fc::electron_velocity_y) = ve[1];
          fluid(iz, iy, ix, fc::electron_velocity_z) = ve[2];
          fluid(iz, iy, ix, fc::electron_pressure)   = pre;
          fluid(iz, iy, ix, fc::ion_density)         = roi;
          fluid(iz, iy, ix, fc::ion_velocity_x)      = vi[0];
          fluid(iz, iy, ix, fc::ion_velocity_y)      = vi[1];
          fluid(iz, iy, ix, fc::ion_velocity_z)      = vi[2];
          fluid(iz, iy, ix, fc::ion_pressure)        = pri;

          for (int c = 0; c < 3; ++c) {
            field_cell(iz, iy, ix, ec::electric_x + c) = ee[c];
            field_cell(iz, iy, ix, ec::magnetic_x + c) = bb[c];
          }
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
          if (iz + 1 < nz) {
            field_staggered(iz, iy, ix, ec::magnetic_z) =
                0.5 * (field_cell(iz, iy, ix, ec::magnetic_z) +
                       field_cell(iz + 1, iy, ix, ec::magnetic_z));
          }
        }
      }
    }
  }
};

class CircularInterface : public hybrid::HybridApplicationInterface
{
public:
  nix::Application::PtrChunk create_chunk(nix::Dims3D dims, nix::Bool3D has_dim, int id) override
  {
    return std::make_unique<CircularChunk>(dims, has_dim, id);
  }
};
} // namespace

int main(int argc, char** argv)
{
  auto                      interface = std::make_shared<CircularInterface>();
  hybrid::HybridApplication app(argc, argv, interface);
  return app.main();
}
