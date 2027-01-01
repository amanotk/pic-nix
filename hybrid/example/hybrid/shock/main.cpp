// -*- C++ -*-
///
/// @brief Collisionless shock in the hybrid model
///
/// A plasma of unit density flows along -x at the speed u0 (in units of the Alfven speed) from the
/// upper x boundary and is reflected by a conducting wall at the lower one, which drives a shock
/// back into the flow. The simulation frame is that of the downstream plasma. The upstream
/// magnetic field makes the angle theta with x, and phi is the angle of its transverse part from
/// y. Ions and electrons have the uniform upstream plasma betas betai and betae.
///
/// The boundaries follow those of the PIC shock example. The particles are reflected at the edge
/// of the domain, with all velocity components reversed, and enter at the opposite edge. In a
/// layer of boundary_margin cells next to each edge the fields are prescribed and the moments are
/// copied from the first cell outside of it. The moments of the cells between the layers are
/// complete without any correction for the particles at the edges.
///
#include "hybrid/hybrid_application.hpp"
#include "hybrid/hybrid_chunk.hpp"

#include "nix/random.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string_view>
#include <variant>

namespace
{
namespace fc = hybrid::field_component;

/// first ID of the injected particles of a chunk; the initial particles have smaller ones
constexpr int64 injected_id(int chunk_id)
{
  return (static_cast<int64>(chunk_id) + 1) << 40;
}

class ShockChunk : public hybrid::HybridChunk
{
public:
  using HybridChunk::HybridChunk;

  void setup(nix::json& config) override
  {
    HybridChunk::setup(config);

    const int     Npc   = config["Npc"].get<int>();
    const float64 delt  = config["delt"].get<float64>();
    const float64 mie   = config["mie"].get<float64>();
    const float64 u0    = config["u0"].get<float64>();
    const float64 theta = config["theta"].get<float64>() / 180 * nix::math::pi;
    const float64 phi   = config["phi"].get<float64>() / 180 * nix::math::pi;
    const float64 betae = config["betae"].get<float64>();
    const float64 betai = config["betai"].get<float64>();
    const float64 taper = config["taper"].get<float64>();

    if (num_species != 1) {
      throw std::invalid_argument("Hybrid shock needs one kinetic species");
    }
    if (!has_xdim() || dims[2] < 4 * boundary_margin) {
      throw std::invalid_argument("Hybrid shock needs chunks of at least " +
                                  std::to_string(4 * boundary_margin) + " cells along x");
    }
    if (Npc <= 0 || !(delt > 0) || !(mie > 0) || !(taper > 0)) {
      throw std::invalid_argument("Hybrid shock Npc, delt, mie and taper must be positive");
    }
    if (!(u0 >= 0) || !(betae >= 0) || !(betai >= 0)) {
      throw std::invalid_argument("Hybrid shock u0, betae and betai must be nonnegative");
    }

    // upstream state in the units of density 1, magnetic field 1 and Alfven speed 1
    const float64 b0  = 1.0;
    const float64 roe = 1.0 / mie;
    const float64 pre = 0.5 * betae * b0 * b0;
    const float64 vti = std::sqrt(0.5 * betai) * b0;
    const float64 bx  = b0 * std::cos(theta);
    const float64 by  = b0 * std::sin(theta) * std::cos(phi);
    const float64 bz  = b0 * std::sin(theta) * std::sin(phi);

    option["boundary"] = {
        {"Npc", Npc},
        {"delt", delt},
        {"u0", u0},
        {"vti", vti},
        {"field", {0.0, -u0 * bz / light_speed, u0 * by / light_speed, bx, by, bz}},
        {"stress", hybrid::make_units(config).ion_charge_to_mass() * (vti * vti - mie * pre)},
        {"entropy", pre / std::pow(roe, adiabatic_index)},
        {"random_seed", option.value("random_seed", 42)},
        {"random_count", 0},
        {"injected", 0},
    };

    // flow velocity along x: zero at the wall and -u0 beyond the distance taper from it
    const auto flow = [&](float64 x) {
      const float64 distance = x - (gxlim[0] + boundary_margin * delx);
      return distance < taper ? -u0 * std::sin(0.5 * nix::math::pi * distance / taper) : -u0;
    };

    //
    // particles
    //
    const int         local_np = Npc * dims[2] * dims[1] * dims[0];
    std::mt19937_64   mt       = make_random_engine();
    nix::rand_uniform uniform(0.0, 1.0);
    nix::rand_normal  normal(0.0, 1.0);

    particles.clear();
    particles.push_back(std::make_shared<nix::XtensorParticle>(local_np * 2, *this));
    auto& p = *particles.back();
    p.m     = 1.0 / Npc;
    p.q     = hybrid::make_units(config).ion_charge_to_mass() * p.m;
    p.Np    = local_np;
    for (int ip = 0; ip < local_np; ++ip) {
      p.xu(ip, 0) = xlim[0] + uniform(mt) * xlim[2];
      p.xu(ip, 1) = ylim[0] + uniform(mt) * ylim[2];
      p.xu(ip, 2) = zlim[0] + uniform(mt) * zlim[2];
      p.xu(ip, 3) = normal(mt) * vti + flow(p.xu(ip, 0));
      p.xu(ip, 4) = normal(mt) * vti;
      p.xu(ip, 5) = normal(mt) * vti;

      const int64 id = static_cast<int64>(myid) * local_np + ip;
      std::memcpy(&p.xu(ip, 6), &id, sizeof(int64));
    }
    p.count(0, p.Np - 1, true, order);
    p.sort();

    //
    // electron fluid and fields
    //
    namespace ec = hybrid::fluid_component;
    fluid.fill(0);
    for (int iz = 0; iz < static_cast<int>(fluid.shape()[0]); ++iz) {
      for (int iy = 0; iy < static_cast<int>(fluid.shape()[1]); ++iy) {
        for (int ix = 0; ix < static_cast<int>(fluid.shape()[2]); ++ix) {
          const float64 vx = flow(xlim[0] + (ix - Lbx + 0.5) * delx);

          fluid(iz, iy, ix, ec::electron_density)    = roe;
          fluid(iz, iy, ix, ec::electron_velocity_x) = vx;
          fluid(iz, iy, ix, ec::electron_pressure)   = pre;

          const float64 field[hybrid::num_field_components] = {
              0, vx * bz / light_speed, -vx * by / light_speed, bx, by, bz};
          for (int c = 0; c < hybrid::num_field_components; ++c) {
            field_cell(iz, iy, ix, c)      = field[c];
            field_staggered(iz, iy, ix, c) = field[c];
          }
        }
      }
    }
  }

  /// the cells between the layers
  hybrid::CellRange get_ohm_range() const override
  {
    auto range = cell_range();
    if (is_physical_boundary(2, -1)) {
      range.Lbx += boundary_margin;
    }
    if (is_physical_boundary(2, +1)) {
      range.Ubx -= boundary_margin;
    }
    return range;
  }

  void set_boundary_halo(const hybrid::HaloRequest& request) override
  {
    const std::string_view name = request.name;
    if (name == "moment_accum") {
      return; // the moments follow with the copy exchange
    }
    if (is_physical_boundary(2, -1)) {
      std::visit([&](auto accessor) { set_wall(name, accessor(*this)); }, request.array);
    }
    if (is_physical_boundary(2, +1)) {
      std::visit([&](auto accessor) { set_upstream(name, accessor(*this)); }, request.array);
    }
  }

  void set_boundary_particle(hybrid::ParticleVec& particles) override
  {
    auto& p = *particles[0];
    if (is_physical_boundary(2, -1)) {
      for (int ip = 0; ip < p.Np; ++ip) {
        if (p.xu(ip, 0) < gxlim[0]) {
          p.xu(ip, 0) = 2 * gxlim[0] - p.xu(ip, 0);
          p.xu(ip, 3) = -p.xu(ip, 3);
          p.xu(ip, 4) = -p.xu(ip, 4);
          p.xu(ip, 5) = -p.xu(ip, 5);
        }
      }
    }
  }

  ///
  /// The particles that left through the upstream boundary are replaced by incoming ones, and the
  /// mean flow brings in Npc * u0 * delt / delx more per cell on average. Together they have the
  /// flux of the drifting Maxwellian.
  ///
  void inject_particle(hybrid::ParticleVec& particles) override
  {
    if (!is_physical_boundary(2, +1)) {
      return;
    }
    auto&         p        = *particles[0];
    auto&         boundary = option["boundary"];
    const float64 delt     = boundary["delt"].get<float64>();
    const float64 u0       = boundary["u0"].get<float64>();
    const float64 vti      = boundary["vti"].get<float64>();
    const int     Npc      = boundary["Npc"].get<int>();
    int64         injected = boundary["injected"].get<int64>();

    std::mt19937_64   mt = make_random_engine();
    nix::rand_uniform uniform(0.0, 1.0);
    nix::rand_normal  normal(0.0, 1.0);

    // a particle of the drifting Maxwellian that has just crossed the boundary; a particle moves
    // by less than a cell per step
    const auto generate = [&](int ip) {
      float64 x, ux;
      do {
        ux = normal(mt) * vti - u0;
        x  = gxlim[1] + uniform(mt) * delx + ux * delt;
      } while (x >= gxlim[1]);
      p.xu(ip, 0) = x;
      p.xu(ip, 1) = ylim[0] + uniform(mt) * ylim[2];
      p.xu(ip, 2) = zlim[0] + uniform(mt) * zlim[2];
      p.xu(ip, 3) = ux;
      p.xu(ip, 4) = normal(mt) * vti;
      p.xu(ip, 5) = normal(mt) * vti;

      const int64 id = injected_id(myid) + injected++;
      std::memcpy(&p.xu(ip, 6), &id, sizeof(int64));
    };

    for (int ip = 0; ip < p.Np; ++ip) {
      if (p.xu(ip, 0) >= gxlim[1]) {
        generate(ip);
      }
    }

    const float64 mean = Npc * u0 * delt / delx * dims[1] * dims[0];
    if (mean > 0) {
      const int num_new = std::poisson_distribution<int>(mean)(mt);
      if (p.Np + num_new > p.Np_total) {
        p.resize(p.Np + num_new);
      }
      for (int ip = p.Np; ip < p.Np + num_new; ++ip) {
        generate(ip);
      }
      p.Np += num_new;
    }
    boundary["injected"] = injected;
  }

private:
  /// a new random sequence for each call and chunk; the count of the calls is in option, which is
  /// saved in the checkpoints and moves with the chunk
  std::mt19937_64 make_random_engine()
  {
    auto&         boundary = option["boundary"];
    const int     seed     = boundary["random_seed"].get<int>();
    const int64   count    = boundary["random_count"].get<int64>();
    std::seed_seq sequence{static_cast<int64>(seed), static_cast<int64>(myid), count};
    boundary["random_count"] = count + 1;
    return std::mt19937_64(sequence);
  }

  /// set component c at ix to scale * (the component at source), for all y and z
  template <typename Array>
  static void set_component(Array& array, int ix, int source, int c, float64 scale)
  {
    auto target = xt::view(array, xt::all(), xt::all(), ix, c);
    target      = scale * xt::view(array, xt::all(), xt::all(), source, c);
  }

  /// copy every component of the cell source to the cells first, ..., last
  template <typename Array>
  static void copy_cells(Array& array, int first, int last, int source)
  {
    for (int ix = first; ix <= last; ++ix) {
      auto target = xt::strided_view(array, {xt::all(), xt::all(), ix, xt::ellipsis()});
      target      = xt::strided_view(array, {xt::all(), xt::all(), source, xt::ellipsis()});
    }
  }

  ///
  /// Conducting wall at the face between the layer and the first cell outside of it: the tangential
  /// electric field is odd and the tangential magnetic field even about the face, so that the
  /// former vanishes on it
  ///
  template <typename Array>
  void set_wall(std::string_view name, Array& array)
  {
    const int     first = Lbx + boundary_margin; // first cell outside of the layer
    const int     last  = first - 1;             // last cell of the layer, and the face of the wall
    const float64 bx    = option["boundary"]["field"][3].template get<float64>();

    if (name == "edge_electric") {
      for (int ix = 0; ix <= last; ++ix) {
        set_component(array, ix, ix, fc::electric_y, 0);
        set_component(array, ix, ix, fc::electric_z, 0);
      }
    } else if (name == "field_cell" || name == "work_field_cell" || name == "push_field") {
      for (int ix = 0; ix <= last; ++ix) {
        const int mirror = 2 * last + 1 - ix;
        set_component(array, ix, mirror, fc::electric_x, -1);
        set_component(array, ix, mirror, fc::electric_y, -1);
        set_component(array, ix, mirror, fc::electric_z, -1);
        xt::view(array, xt::all(), xt::all(), ix, static_cast<int>(fc::magnetic_x)) = bx;
        set_component(array, ix, mirror, fc::magnetic_y, +1);
        set_component(array, ix, mirror, fc::magnetic_z, +1);
      }
    } else if (name == "faraday_electric") {
      // tangential E zero on the wall as above, but the normal one mirrored
      for (int ix = 0; ix <= last; ++ix) {
        const int mirror = 2 * last + 1 - ix;
        set_component(array, ix, mirror, fc::electric_x, +1);
        set_component(array, ix, mirror, fc::electric_y, -1);
        set_component(array, ix, mirror, fc::electric_z, -1);
      }
    } else if (name == "field_staggered" || name == "work_field_staggered") {
      // the corners of index last are on the wall and follow from Faraday's law
      const int corner = magnetic_grid == hybrid::MagneticGrid::Corner ? 1 : 0;
      for (int ix = 0; ix <= last - corner; ++ix) {
        const int mirror = 2 * last + 1 - corner - ix;
        xt::view(array, xt::all(), xt::all(), ix, static_cast<int>(fc::magnetic_x)) = bx;
        set_component(array, ix, mirror, fc::magnetic_y, +1);
        set_component(array, ix, mirror, fc::magnetic_z, +1);
      }
    } else {
      copy_cells(array, 0, last, first);
    }
  }

  /// upstream boundary: the fields and the electron entropy are those of the incoming plasma
  template <typename Array>
  void set_upstream(std::string_view name, Array& array)
  {
    const int  last     = Ubx - boundary_margin; // last cell outside of the layer, and the face
    const int  end      = static_cast<int>(array.shape()[2]);
    const auto upstream = option["boundary"]["field"].template get<std::array<float64, 6>>();

    const bool corner = magnetic_grid == hybrid::MagneticGrid::Corner;

    const auto fill = [&](int ix, int c, float64 value) {
      xt::view(array, xt::all(), xt::all(), ix, c) = value;
    };
    // the mean of the cells on both sides of the boundary is the given value
    const auto reflect = [&](int ix, int c, float64 value) {
      set_component(array, ix, 2 * last + 1 - ix, c, -1);
      xt::view(array, xt::all(), xt::all(), ix, c) += 2 * value;
    };

    if (name == "edge_electric") {
      for (int ix = last; ix < end; ++ix) {
        fill(ix, fc::electric_y, upstream[fc::electric_y]);
        fill(ix, fc::electric_z, upstream[fc::electric_z]);
      }
    } else if (name == "field_cell" || name == "work_field_cell" || name == "push_field") {
      for (int ix = last + 1; ix < end; ++ix) {
        for (int c = 0; c < hybrid::num_field_components; ++c) {
          fill(ix, c, upstream[c]);
        }
        if (corner && name != "push_field") {
          // the tangential E of the upstream plasma on the boundary, also for the curl of E
          // ("faraday_electric" keeps it), Ohm's law and the filter
          set_component(array, ix, 2 * last + 1 - ix, fc::electric_x, +1);
          reflect(ix, fc::electric_y, upstream[fc::electric_y]);
          reflect(ix, fc::electric_z, upstream[fc::electric_z]);
        }
      }
    } else if (name == "faraday_electric") {
      return;
    } else if (name == "field_staggered" || name == "work_field_staggered") {
      if (!corner) {
        fill(last, fc::magnetic_x, upstream[fc::magnetic_x]);
      }
      for (int ix = last + 1; ix < end; ++ix) {
        for (int c = fc::magnetic_x; c <= fc::magnetic_z; ++c) {
          fill(ix, c, upstream[c]);
        }
      }
    } else if (name == "electron_entropy" || name == "work_entropy") {
      for (int ix = last + 1; ix < end; ++ix) {
        fill(ix, 0, option["boundary"]["entropy"].template get<float64>());
      }
    } else {
      copy_cells(array, last + 1, end - 1, last);
      if (name == "ohm_moment" && corner) {
        // the stress of the incoming plasma on the boundary, isotropic without a current. The
        // electron velocity next to the boundary would grow with a copy from inside, and slowly
        // with this stress or the upstream E in the layer instead of on the boundary.
        namespace mc        = hybrid::moment_component;
        const float64 value = option["boundary"]["stress"].template get<float64>();
        for (int ix = last + 1; ix < end; ++ix) {
          for (int c = mc::stress_xx; c <= mc::stress_zx; ++c) {
            reflect(ix, c, c <= mc::stress_zz ? value : 0);
          }
        }
      }
    }
  }
};

class ShockInterface : public hybrid::HybridApplicationInterface
{
public:
  nix::Application::PtrChunk create_chunk(Dims3D dims, Bool3D has_dim, int id) override
  {
    return std::make_unique<ShockChunk>(dims, has_dim, id);
  }

  /// the ions
  int get_species_count(const nix::json&) override
  {
    return 1;
  }
};

class ShockApplication : public hybrid::HybridApplication
{
public:
  using HybridApplication::HybridApplication;

  std::unique_ptr<nix::ChunkMap> create_chunkmap() override
  {
    auto chunkmap = HybridApplication::create_chunkmap();
    chunkmap->set_periodicity(1, 1, 0); // boundaries in x
    return chunkmap;
  }
};
} // namespace

int main(int argc, char** argv)
{
  auto             interface = std::make_shared<ShockInterface>();
  ShockApplication app(argc, argv, interface);
  return app.main();
}
