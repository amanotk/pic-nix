// -*- C++ -*-
#ifndef _HYBRID_HISTORY_DIAG_HPP_
#define _HYBRID_HISTORY_DIAG_HPP_

#include "hybrid/diag/hybrid_diag.hpp"
#include "hybrid/hybrid_chunk.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>

namespace hybrid
{
class HistoryDiag : public HybridDiag
{
protected:
  bool restart_marked = false; ///< restart marker written in this run

public:
  static constexpr const char* diag_name = "history";

  HistoryDiag(PtrInterface interface) : HybridDiag(diag_name, interface)
  {
  }

  void operator()(nix::json& config) override
  {
    auto data = interface->get_data();
    auto Ns   = interface->get_num_species();

    if (require_diagnostic(data.curstep, config) == false)
      return;

    // B^2/2, the electron and ion fluid energies, and the kinetic energy of each species
    constexpr int        num_grid = 3;
    const int            size     = num_grid + Ns;
    std::vector<float64> history(size);

    std::fill(history.begin(), history.end(), 0.0);

    for (int i = 0; i < data.chunkvec.size(); i++) {
      auto chunk     = static_cast<HybridChunk*>(data.chunkvec[i].get());
      auto chunkdata = chunk->state();
      // corner values are the magnetic field of the scheme: their cell average has less energy
      const bool corner  = chunkdata.magnetic_grid == MagneticGrid::Corner;
      auto&      field   = corner ? chunkdata.field_staggered : chunkdata.field_cell;
      auto&      fluid   = chunkdata.fluid;
      auto       thermal = 1.0 / (chunkdata.adiabatic_index - 1.0);

      // the kinetic and thermal energy of a fluid from its density, velocity and pressure; an
      // inactive fluid (zero density: the ion fluid of standard hybrid) has none, since its
      // pressure slot only holds the residual of the energy update
      auto fluid_energy = [&](int iz, int iy, int ix, int density) {
        float64 rho = fluid(iz, iy, ix, density);
        if (rho == 0) {
          return 0.0;
        }
        float64 vx = fluid(iz, iy, ix, density + 1);
        float64 vy = fluid(iz, iy, ix, density + 2);
        float64 vz = fluid(iz, iy, ix, density + 3);
        float64 p  = fluid(iz, iy, ix, density + 4);
        return 0.5 * rho * (vx * vx + vy * vy + vz * vz) + thermal * p;
      };

      // magnetic energy B^2/2, and the electron and ion fluid energies
      for (int iz = chunkdata.Lbz; iz <= chunkdata.Ubz; ++iz) {
        for (int iy = chunkdata.Lby; iy <= chunkdata.Uby; ++iy) {
          for (int ix = chunkdata.Lbx; ix <= chunkdata.Ubx; ++ix) {
            float64 bx = field(iz, iy, ix, field_component::magnetic_x);
            float64 by = field(iz, iy, ix, field_component::magnetic_y);
            float64 bz = field(iz, iy, ix, field_component::magnetic_z);
            history[0] += 0.5 * (bx * bx + by * by + bz * bz);
            history[1] += fluid_energy(iz, iy, ix, fluid_component::electron_density);
            history[2] += fluid_energy(iz, iy, ix, fluid_component::ion_density);
          }
        }
      }

      // per-species kinetic energy
      for (int is = 0; is < Ns && is < static_cast<int>(chunkdata.particles.size()); ++is) {
        auto& particle = chunkdata.particles[is];
        for (int ip = 0; ip < particle->Np; ++ip) {
          float64 vx = particle->xu(ip, 3);
          float64 vy = particle->xu(ip, 4);
          float64 vz = particle->xu(ip, 5);
          history[num_grid + is] += 0.5 * particle->m * (vx * vx + vy * vy + vz * vz);
        }
      }
    }

    {
      void* sndptr = history.data();
      void* rcvptr = nullptr;

      if (data.thisrank == 0) {
        sndptr = MPI_IN_PLACE;
        rcvptr = history.data();
      }

      MPI_Reduce(sndptr, rcvptr, size, MPI_FLOAT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    }

    if (data.thisrank == 0) {
      std::string dirname  = format_dirname("");
      std::string filename = dirname + "history.txt";
      std::string msg      = "";

      // only a fresh run starts a new file; a restarted run keeps appending
      if (is_restart_run() == false && is_initial_step(data.curstep, config) == true) {
        std::filesystem::remove(filename);
      }

      // header for a new file
      if (std::filesystem::exists(filename) == false || std::filesystem::is_empty(filename)) {
        msg += fmt::format("# {:>8} {:>13}", "step", "time");
        msg += fmt::format(" {:>13} {:>13} {:>13}", "B^2/2", "fluid_ele", "fluid_ion");
        for (int is = 0; is < Ns; ++is) {
          msg += fmt::format(" {:>13}", fmt::format("kinetic_{:02d}", is));
        }
        msg += "\n";
      }

      // a restarted run marks where it restarted from before its first record
      if (is_restart_run() == true && restart_marked == false) {
        msg += fmt::format("# restart_step = {}\n", get_restart_step());
        restart_marked = true;
      }

      msg += fmt::format("  {:>8} {:13.6e}", nix::format_step(data.curstep), data.curtime);
      for (int is = 0; is < size; ++is) {
        msg += fmt::format(" {:13.6e}", history[is]);
      }
      msg += "\n";

      std::cout << msg << std::flush;

      if (make_sure_directory_exists(filename) == true) {
        std::ofstream ofs(filename, nix::text_append);
        ofs << msg << std::flush;
        ofs.close();
      }
    }
  }
};
} // namespace hybrid

#endif
