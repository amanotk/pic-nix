// -*- C++ -*-
#include "diag/ascent.hpp"

#include <conduit_blueprint.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace
{
constexpr int num_species = 2;

/// value of a component of an array at the interior cell (jz, jy, jx), counted from zero
double value_of(int array, int component, int jz, int jy, int jx)
{
  return 1.0e5 * array + 1.0e3 * component + 100.0 * jz + 10.0 * jy + jx;
}

/// chunk id of a domain of two chunks along x, with (3, 4) cells in z and y if they have extent
std::unique_ptr<hybrid::HybridChunk> make_chunk(int id, bool is_3d)
{
  const Dims3D dims      = {is_3d ? 3 : 1, is_3d ? 4 : 1, 5};
  const Bool3D has_dim   = {is_3d, is_3d, true};
  const int    offset[3] = {0, 0, 5 * id};
  const int    global[3] = {dims[0], dims[1], 10};
  nix::json    config    = {{"Ns", num_species},
                            {"cc", 10.0},
                            {"gamma", 5.0 / 3.0},
                            {"delh", 0.5},
                            {"option", nix::json::object()}};

  auto chunk = std::make_unique<hybrid::HybridChunk>(dims, has_dim, id);
  chunk->set_global_context(offset, global);
  chunk->setup(config);

  // the ghost cells keep a value that must not be published
  auto data = chunk->state();
  data.field_cell.fill(-1.0);
  data.fluid.fill(-1.0);
  data.moment_kinetic.fill(-1.0);
  for (int jz = 0; jz < dims[0]; ++jz) {
    for (int jy = 0; jy < dims[1]; ++jy) {
      for (int jx = 0; jx < dims[2]; ++jx) {
        const int iz = data.Lbz + jz;
        const int iy = data.Lby + jy;
        const int ix = data.Lbx + jx;
        for (int c = 0; c < hybrid::num_field_components; ++c) {
          data.field_cell(iz, iy, ix, c) = value_of(0, c, jz, jy, jx);
        }
        for (int c = 0; c < hybrid::num_fluid_components; ++c) {
          data.fluid(iz, iy, ix, c) = value_of(1, c, jz, jy, jx);
        }
        for (int s = 0; s < num_species; ++s) {
          for (int c = 0; c < hybrid::num_moment_components; ++c) {
            data.moment_kinetic(iz, iy, ix, s, c) = value_of(2 + s, c, jz, jy, jx);
          }
        }
      }
    }
  }

  // particles of species 1 only
  auto& particle        = *data.particles[1];
  data.particles[0]->Np = 0;
  particle.Np           = 2;
  for (int ip = 0; ip < 2; ++ip) {
    for (int c = 0; c < 7; ++c) {
      particle.xu(ip, c) = 10.0 * ip + c;
    }
  }
  return chunk;
}

/// whether the values of a node are those of a component of an array at the interior cells
bool has_values(const conduit::Node& node, int array, int component, const std::vector<int>& dims)
{
  if (node.dtype().number_of_elements() != dims[0] * dims[1] * dims[2]) {
    return false;
  }
  const double* values = node.as_float64_ptr();
  bool          status = true;
  for (int jz = 0; jz < dims[0]; ++jz) {
    for (int jy = 0; jy < dims[1]; ++jy) {
      for (int jx = 0; jx < dims[2]; ++jx) {
        status = status && *values++ == value_of(array, component, jz, jy, jx);
      }
    }
  }
  return status;
}
} // namespace

TEST_CASE("Ascent publication of Hybrid has the state of every chunk")
{
  const std::vector<const char*> moments = {"M0",  "Mx",  "My",  "Mz",  "Txx",
                                            "Tyy", "Tzz", "Txy", "Tyz", "Tzx"};
  const std::vector<const char*> axes    = {"x", "y", "z"};
  const nix::json                config  = {{"parameter", {{"Nx", 10}}}};

  for (const bool is_3d : {true, false}) {
    INFO("3D " << is_3d);
    const std::vector<std::unique_ptr<hybrid::HybridChunk>> owner = [&] {
      std::vector<std::unique_ptr<hybrid::HybridChunk>> chunks;
      chunks.push_back(make_chunk(0, is_3d));
      chunks.push_back(make_chunk(1, is_3d));
      return chunks;
    }();

    hybrid::AscentOptions options;
    options.momentum_flux = true;
    options.raw_particles = true;
    auto publication =
        hybrid::AscentBuilder::build({owner[0].get(), owner[1].get()}, 7, 1.5, config, options);

    conduit::Node info;
    REQUIRE(conduit::blueprint::mesh::verify(publication.node, info));
    REQUIRE(publication.node.number_of_children() == 2);

    for (int id = 0; id < 2; ++id) {
      auto&      domain = publication.node["domain_" + std::to_string(id)];
      const auto dims   = owner[id]->get_dims();
      REQUIRE(domain["state/domain_id"].to_int() == id);
      REQUIRE(domain["state/cycle"].to_int() == 7);
      REQUIRE(domain["state/time"].to_double() == 1.5);
      REQUIRE(domain["coordsets/cell_coords/dims/i"].to_int() == 6);
      REQUIRE(domain["coordsets/cell_coords/origin/x"].to_double() == Catch::Approx(2.5 * id));
      REQUIRE(domain["coordsets/cell_coords/spacing/dx"].to_double() == Catch::Approx(0.5));
      REQUIRE(domain.has_path("coordsets/cell_coords/dims/k") == is_3d);

      auto& fields = domain["fields"];
      for (int c = 0; c < 3; ++c) {
        REQUIRE(has_values(fields["E/values"][axes[c]], 0, c, dims));
        REQUIRE(has_values(fields["B/values"][axes[c]], 0, c + 3, dims));
        REQUIRE(has_values(fields["ele_vel/values"][axes[c]], 1, c + 1, dims));
        REQUIRE(has_values(fields["ion_vel/values"][axes[c]], 1, c + 6, dims));
      }
      REQUIRE(has_values(fields["ele_den/values"], 1, 0, dims));
      REQUIRE(has_values(fields["ele_pre/values"], 1, 4, dims));
      REQUIRE(has_values(fields["ion_den/values"], 1, 5, dims));
      REQUIRE(has_values(fields["ion_pre/values"], 1, 9, dims));
      for (int s = 0; s < num_species; ++s) {
        for (int c = 0; c < hybrid::num_moment_components; ++c) {
          const std::string name = "um0" + std::to_string(s) + "_" + moments[c];
          INFO(name);
          REQUIRE(has_values(fields[name]["values"], 2 + s, c, dims));
        }
      }

      // the particles are not copied
      REQUIRE_FALSE(domain.has_path("pic/particles/particle00"));
      auto& xu = domain["pic/particles/particle01/xu"];
      REQUIRE(xu.dtype().number_of_elements() == 14);
      REQUIRE(xu.as_float64_ptr() == owner[id]->state().particles[1]->xu.data());

      REQUIRE(domain.has_path("pic/config") == (id == 0));
    }
    REQUIRE(nix::json::parse(publication.node["domain_0/pic/config"].as_string()) == config);
  }
}

TEST_CASE("Ascent publication of Hybrid follows the options")
{
  auto chunk = make_chunk(0, false);

  auto  defaults = hybrid::AscentBuilder::build({chunk.get()}, 0, 0.0, nix::json::object());
  auto& fields   = defaults.node["domain_0/fields"];
  REQUIRE(fields.has_child("E"));
  REQUIRE(fields.has_child("B"));
  REQUIRE(fields.has_child("ele_den"));
  REQUIRE(fields.has_child("um01_Mz"));
  REQUIRE_FALSE(fields.has_child("um01_Txx"));
  REQUIRE_FALSE(defaults.node["domain_0"].has_path("pic/particles"));

  hybrid::AscentOptions options;
  for (const auto& [key, member] : hybrid::AscentBuilder::option_keys) {
    options.*member = false;
  }
  auto mesh = hybrid::AscentBuilder::build({chunk.get()}, 0, 0.0, nix::json::object(), options);
  REQUIRE(mesh.node["domain_0"].has_path("topologies/cell_mesh"));
  REQUIRE_FALSE(mesh.node["domain_0"].has_child("fields"));

  REQUIRE(hybrid::AscentBuilder::build({}, 0, 0.0, nix::json::object()).node.dtype().is_empty());
}
