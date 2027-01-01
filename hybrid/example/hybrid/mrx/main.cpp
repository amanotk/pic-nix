// -*- C++ -*-
///
/// @brief Magnetic reconnection in the hybrid model
///
/// Two antiparallel Harris sheets in the x-y plane of a periodic domain,
///
///     B_x = B0 [tanh((y - y1) / lcs) - tanh((y - y2) / lcs) - 1],  y1,2 = -+ Ly / 4,
///     n = sech^2((y - y1) / lcs) + sech^2((y - y2) / lcs) + nbg,   p_s = n T_s,
///
/// with uniform temperatures, T_i + T_e = B0^2 / 2 and T_i / T_e = tie. The ions are particles and
/// the electrons an adiabatic fluid. The plasma of the sheets drifts along z with the diamagnetic
/// velocities, v_i / v_e = -tie, and the background is at rest, so that both are in force balance
/// with E = 0. The perturbation A_z = -da cos(2 pi x / Lx) sin(2 pi y / Ly) starts an X-line on
/// each sheet at x = 0 (the coordinates are measured from the center of the domain); the electrons
/// carry its current. Each half of the domain corresponds to the two-fluid example qntf/mrx.
///
#include "hybrid/hybrid_application.hpp"
#include "hybrid/hybrid_chunk.hpp"

#include "nix/random.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace
{
class MrxChunk : public hybrid::HybridChunk
{
public:
  using HybridChunk::HybridChunk;

  void setup(nix::json& config) override
  {
    HybridChunk::setup(config);

    int random_seed = option.value("random_seed", 42);
    // incorporate chunk ID so each chunk gets a distinct, reproducible sequence
    random_seed += 1000 * myid;
    const int     Npc = config["Npc"].get<int>();
    const float64 mie = config["mie"].get<float64>();
    const float64 tie = config["tie"].get<float64>();
    const float64 nbg = config["nbg"].get<float64>();
    const float64 lcs = config["lcs"].get<float64>();
    const float64 da  = config["da"].get<float64>();

    if (!has_xdim() || !has_ydim()) {
      throw std::invalid_argument("Hybrid mrx setup requires a grid in the x-y plane");
    }
    if (num_species != 1) {
      throw std::invalid_argument("Hybrid mrx setup has one kinetic species");
    }
    if (Npc <= 0) {
      throw std::invalid_argument("Hybrid mrx Npc must be positive");
    }
    if (!std::isfinite(mie) || mie <= 0 || !std::isfinite(tie) || tie <= 0) {
      throw std::invalid_argument("Hybrid mrx mie and tie must be positive and finite");
    }
    if (!std::isfinite(nbg) || nbg <= 0 || !std::isfinite(lcs) || lcs <= 0) {
      throw std::invalid_argument("Hybrid mrx nbg and lcs must be positive and finite");
    }
    if (!std::isfinite(da)) {
      throw std::invalid_argument("Hybrid mrx da must be finite");
    }

    const auto    units = hybrid::make_units(config);
    const float64 b0    = 1.0;
    const float64 me    = 1.0 / mie;
    const float64 ti    = 0.5 * b0 * b0 * tie / (1 + tie);
    const float64 te    = 0.5 * b0 * b0 / (1 + tie);
    const float64 vti   = std::sqrt(ti);
    // diamagnetic drift velocities of the first sheet (y = -Ly / 4), reversed at the second one
    const float64 vdi = -2 * ti / b0 * units.di / lcs;
    const float64 vde = +2 * te / b0 * units.di / lcs;

    // the center of the domain, the sheet positions relative to it, and half of the domain
    // length in y, which is also the width covered by the particles of each sheet
    const float64 xcenter = gxlim[0] + 0.5 * gxlim[2];
    const float64 ycenter = gylim[0] + 0.5 * gylim[2];
    const float64 yhalf   = 0.5 * gylim[2];
    const float64 kx      = nix::math::pi2 / gxlim[2];
    const float64 ky      = nix::math::pi2 / gylim[2];

    const std::array<float64, 2> sheet_y     = {-0.5 * yhalf, +0.5 * yhalf};
    const std::array<float64, 2> sheet_drift = {vdi, -vdi};

    // Npc is the number of particles per cell of the mean density
    const float64 mean_density = nbg + 2 * lcs * std::tanh(0.5 * yhalf / lcs) / yhalf;
    const float64 weight       = mean_density / Npc;

    // particles of this chunk: the background and the part of each sheet inside it
    const float64 ya         = ylim[0] - ycenter;
    const float64 yb         = ylim[1] - ycenter;
    const float64 cells_xz   = static_cast<float64>(dims[2]) * dims[0];
    const int     background = static_cast<int>(std::llround(nbg * cells_xz * dims[1] / weight));

    std::array<int, 2>     sheet_count = {0, 0};
    std::array<float64, 2> tanh_lower  = {0, 0};
    std::array<float64, 2> tanh_upper  = {0, 0};
    for (int sheet = 0; sheet < 2; ++sheet) {
      const float64 lower = std::max(ya, sheet_y[sheet] - 0.5 * yhalf);
      const float64 upper = std::min(yb, sheet_y[sheet] + 0.5 * yhalf);
      if (lower < upper) {
        tanh_lower[sheet] = std::tanh((lower - sheet_y[sheet]) / lcs);
        tanh_upper[sheet] = std::tanh((upper - sheet_y[sheet]) / lcs);
        const float64 cells =
            cells_xz * lcs * (tanh_upper[sheet] - tanh_lower[sheet]) / dely; // at n = 1
        sheet_count[sheet] = static_cast<int>(std::llround(cells / weight));
      }
    }
    const int local_np = background + sheet_count[0] + sheet_count[1];

    std::mt19937_64   mtp(random_seed);
    std::mt19937_64   mtv(random_seed + 1);
    nix::rand_uniform uniform(0.0, 1.0);
    nix::rand_normal  normal(0.0, 1.0);

    particles.clear();
    particles.push_back(std::make_shared<nix::XtensorParticle>(local_np * 2, *this));
    auto& p = *particles.back();
    p.q     = units.ion_charge_to_mass() * weight;
    p.m     = weight;
    p.Np    = local_np;

    // IDs are unique if no chunk loads more than id_stride particles
    const int64 id_stride = static_cast<int64>(1) << 32;

    int ip = 0;
    for (int population = 0; population < 3; ++population) {
      // 0 is the background, 1 and 2 are the sheets
      const int sheet = population - 1;
      const int count = population == 0 ? background : sheet_count[sheet];
      for (int n = 0; n < count; ++n, ++ip) {
        p.xu(ip, 0) = xlim[0] + uniform(mtp) * xlim[2];
        if (population == 0) {
          p.xu(ip, 1) = ylim[0] + uniform(mtp) * ylim[2];
        } else {
          const float64 t =
              tanh_lower[sheet] + uniform(mtp) * (tanh_upper[sheet] - tanh_lower[sheet]);
          p.xu(ip, 1) = ycenter + sheet_y[sheet] + lcs * std::atanh(t);
        }
        p.xu(ip, 2) = zlim[0] + uniform(mtp) * zlim[2];

        p.xu(ip, 3) = normal(mtv) * vti;
        p.xu(ip, 4) = normal(mtv) * vti;
        p.xu(ip, 5) = normal(mtv) * vti + (population == 0 ? 0 : sheet_drift[sheet]);

        int64 id = id_stride * myid + ip;
        std::memcpy(&p.xu(ip, 6), &id, sizeof(int64));
      }
    }
    p.count(0, p.Np - 1, true, order);
    p.sort();

    namespace fc = hybrid::fluid_component;
    namespace ec = hybrid::field_component;

    const int nz = static_cast<int>(fluid.shape()[0]);
    const int ny = static_cast<int>(fluid.shape()[1]);
    const int nx = static_cast<int>(fluid.shape()[2]);
    for (int iz = 0; iz < nz; ++iz) {
      for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
          const float64 x = xlim[0] + (ix - Lbx + 0.5) * delx - xcenter;
          const float64 y = ylim[0] + (iy - Lby + 0.5) * dely - ycenter;

          const float64 y1    = y - sheet_y[0];
          const float64 y2    = y - sheet_y[1];
          const float64 cosh1 = std::cosh(y1 / lcs);
          const float64 cosh2 = std::cosh(y2 / lcs);
          const float64 bx    = b0 * (std::tanh(y1 / lcs) - std::tanh(y2 / lcs) - 1) -
                             da * ky * std::cos(kx * x) * std::cos(ky * y);
          const float64 by = -da * kx * std::sin(kx * x) * std::sin(ky * y);
          // curl of the perturbation
          const float64 jz = -da * (kx * kx + ky * ky) * std::cos(kx * x) * std::sin(ky * y);

          const float64 ncs1    = 1 / (cosh1 * cosh1);
          const float64 ncs2    = 1 / (cosh2 * cosh2);
          const float64 density = ncs1 + ncs2 + nbg;

          fluid(iz, iy, ix, fc::electron_density)    = density * me;
          fluid(iz, iy, ix, fc::electron_velocity_x) = 0;
          fluid(iz, iy, ix, fc::electron_velocity_y) = 0;
          fluid(iz, iy, ix, fc::electron_velocity_z) =
              (vde * (ncs1 - ncs2) - units.di * jz) / density;
          fluid(iz, iy, ix, fc::electron_pressure) = density * te;
          // no ion fluid
          fluid(iz, iy, ix, fc::ion_density)    = 0;
          fluid(iz, iy, ix, fc::ion_velocity_x) = 0;
          fluid(iz, iy, ix, fc::ion_velocity_y) = 0;
          fluid(iz, iy, ix, fc::ion_velocity_z) = 0;
          fluid(iz, iy, ix, fc::ion_pressure)   = 0;

          field_cell(iz, iy, ix, ec::electric_x) = 0;
          field_cell(iz, iy, ix, ec::electric_y) = 0;
          field_cell(iz, iy, ix, ec::electric_z) = 0;
          field_cell(iz, iy, ix, ec::magnetic_x) = bx;
          field_cell(iz, iy, ix, ec::magnetic_y) = by;
          field_cell(iz, iy, ix, ec::magnetic_z) = 0;
        }
      }
    }

    if (magnetic_grid == hybrid::MagneticGrid::Corner) {
      // the sheets at the corners and the perturbation from its vector potential
      nix::Array4D<float64> potential;
      potential.resize({static_cast<size_t>(nz), static_cast<size_t>(ny), static_cast<size_t>(nx),
                        hybrid::num_vector_components});
      potential.fill(0);
      field_staggered.fill(0);
      for (int iz = 0; iz < nz; ++iz) {
        for (int iy = 0; iy < ny; ++iy) {
          for (int ix = 0; ix < nx; ++ix) {
            const float64 x = xlim[0] + (ix - Lbx + 0.5) * delx - xcenter;
            const float64 y = ylim[0] + (iy - Lby + 0.5) * dely - ycenter;

            const float64 y1 = y + 0.5 * dely - sheet_y[0];
            const float64 y2 = y + 0.5 * dely - sheet_y[1];

            field_staggered(iz, iy, ix, ec::magnetic_x) =
                b0 * (std::tanh(y1 / lcs) - std::tanh(y2 / lcs) - 1);
            potential(iz, iy, ix, 2) = -da * std::cos(kx * x) * std::sin(ky * y);
          }
        }
      }
      add_corner_magnetic(potential);
      return;
    }

    // staggered magnetic field from the cell values; the last layer of the halo is filled by the
    // halo exchange after the setup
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

class MrxInterface : public hybrid::HybridApplicationInterface
{
public:
  nix::Application::PtrChunk create_chunk(Dims3D dims, Bool3D has_dim, int id) override
  {
    return std::make_unique<MrxChunk>(dims, has_dim, id);
  }

  /// one ion species
  int get_species_count(const nix::json&) override
  {
    return 1;
  }
};
} // namespace

int main(int argc, char** argv)
{
  auto                      interface = std::make_shared<MrxInterface>();
  hybrid::HybridApplication app(argc, argv, interface);
  return app.main();
}
