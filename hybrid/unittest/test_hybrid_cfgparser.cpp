// -*- C++ -*-
#include "hybrid_cfgparser.hpp"
#include "scheme/scheme.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <string>

namespace
{
nix::json configuration(int nx, int ny, int nz)
{
  return {
      {"application", {{"basedir", "data"}}},
      {"diagnostic", nix::json::array()},
      {"parameter",
       {{"Nx", nx}, {"Ny", ny}, {"Nz", nz}, {"Cx", 1}, {"Cy", 1}, {"Cz", 1}, {"delt", 0.1}}},
  };
}

hybrid::HybridCfgParser::DomainLength fixed_length(float64 length)
{
  return [length](const nix::json&) { return length; };
}
} // namespace

TEST_CASE("HybridCfgParser derives delh from the domain length and the longest direction")
{
  hybrid::HybridCfgParser parser(fixed_length(2.0));

  auto object = configuration(40, 16, 1);
  REQUIRE(parser.validate(object));
  REQUIRE(object["parameter"]["delh"].get<float64>() == 2.0 / 40);

  object = configuration(1, 1, 64);
  REQUIRE(parser.validate(object));
  REQUIRE(object["parameter"]["delh"].get<float64>() == 2.0 / 64);
}

TEST_CASE("HybridCfgParser reads the domain length from the parameters")
{
  hybrid::HybridCfgParser parser(
      [](const nix::json& parameter) { return parameter.value("length", 1.0); });

  auto object                   = configuration(64, 32, 1);
  object["parameter"]["length"] = 8.0;
  REQUIRE(parser.validate(object));
  REQUIRE(object["parameter"]["delh"].get<float64>() == 8.0 / 64);
}

TEST_CASE("HybridCfgParser rejects delh for a fixed domain")
{
  hybrid::HybridCfgParser parser(fixed_length(1.0));

  auto object                 = configuration(100, 1, 1);
  object["parameter"]["delh"] = 0.01;
  REQUIRE_FALSE(parser.validate(object));
}

TEST_CASE("HybridCfgParser rejects an invalid domain length")
{
  for (float64 length : {-1.0, std::nan("")}) {
    hybrid::HybridCfgParser parser(fixed_length(length));
    auto                    object = configuration(16, 1, 1);
    REQUIRE_FALSE(parser.validate(object));
  }
}

TEST_CASE("HybridCfgParser requires delh without a fixed domain")
{
  hybrid::HybridCfgParser parser;

  auto object = configuration(16, 1, 1);
  REQUIRE_FALSE(parser.validate(object));

  object["parameter"]["delh"] = 0.5;
  REQUIRE(parser.validate(object));
  REQUIRE(object["parameter"]["delh"].get<float64>() == 0.5);
}

namespace
{
/// configuration without a fixed domain, with the given extra parameters
nix::json model_configuration(const nix::json& extra)
{
  auto object                  = configuration(8, 1, 1);
  object["parameter"]["delh"]  = 1.0;
  object["parameter"]["cc"]    = 1.0e+4;
  object["parameter"]["gamma"] = 5.0 / 3.0;
  for (const auto& [key, value] : extra.items()) {
    object["parameter"][key] = value;
  }
  return object;
}

bool validates(const nix::json& extra)
{
  hybrid::HybridCfgParser parser;
  auto                    object = model_configuration(extra);
  return parser.validate(object);
}

/// validate a configuration in place, filling in its defaults
bool normalizes(nix::json& object)
{
  hybrid::HybridCfgParser parser;
  return parser.validate(object);
}
} // namespace

TEST_CASE("HybridCfgParser defaults Ns to 0 and the model to qntf")
{
  hybrid::HybridCfgParser parser;
  auto                    object = model_configuration(nix::json::object());
  REQUIRE(parser.validate(object));
  REQUIRE(object["parameter"]["Ns"].get<int>() == 0);
  REQUIRE(object["parameter"]["model"].get<std::string>() == "qntf");

  const auto model = hybrid::make_model(object["parameter"]);
  REQUIRE(model.kind == hybrid::ModelKind::Qntf);
  REQUIRE(model.num_kinetic_species == 0);
  REQUIRE(model.ion_fluid);
}

TEST_CASE("HybridCfgParser chooses the hybrid model for kinetic species")
{
  hybrid::HybridCfgParser parser;
  auto                    object = model_configuration({{"Ns", 2}});
  REQUIRE(parser.validate(object));
  REQUIRE(object["parameter"]["model"].get<std::string>() == "hybrid");

  const auto model = hybrid::make_model(object["parameter"]);
  REQUIRE(model.kind == hybrid::ModelKind::Hybrid);
  REQUIRE(model.num_kinetic_species == 2);
  // standard hybrid until the application finds a nonzero ion fluid density
  REQUIRE_FALSE(model.ion_fluid);
  REQUIRE(model.fluid_ion_charge_to_mass() == 0);
}

TEST_CASE("HybridCfgParser takes Ns from an example with a fixed number of species")
{
  const auto species = [](int count) { return [count](const nix::json&) { return count; }; };

  SECTION("Ns left out")
  {
    hybrid::HybridCfgParser parser(nullptr, species(2));
    auto                    object = model_configuration(nix::json::object());
    REQUIRE(parser.validate(object));
    REQUIRE(object["parameter"]["Ns"].get<int>() == 2);
    REQUIRE(object["parameter"]["model"].get<std::string>() == "hybrid");
  }

  SECTION("Ns given with the same value")
  {
    hybrid::HybridCfgParser parser(nullptr, species(1));
    auto                    object = model_configuration({{"Ns", 1}});
    REQUIRE(parser.validate(object));
    REQUIRE(object["parameter"]["Ns"].get<int>() == 1);
  }

  SECTION("Ns given with another value")
  {
    hybrid::HybridCfgParser parser(nullptr, species(0));
    auto                    object = model_configuration({{"Ns", 2}});
    REQUIRE_FALSE(parser.validate(object));
    object = model_configuration({{"Ns", "0"}});
    REQUIRE_FALSE(parser.validate(object));
  }

  SECTION("a negative count reads Ns from the configuration")
  {
    hybrid::HybridCfgParser parser(nullptr, species(-1));
    auto                    object = model_configuration({{"Ns", 3}});
    REQUIRE(parser.validate(object));
    REQUIRE(object["parameter"]["Ns"].get<int>() == 3);
  }
}

TEST_CASE("HybridCfgParser accepts a model that matches the kinetic species")
{
  REQUIRE(validates({{"model", "qntf"}}));
  REQUIRE(validates({{"model", "qntf"}, {"Ns", 0}, {"scheme", "rk3"}}));
  REQUIRE(validates({{"model", "hybrid"}, {"Ns", 1}, {"scheme", "pcc2"}}));
  REQUIRE(validates({{"model", "hybrid"}, {"Ns", 1}, {"scheme", "ab3"}}));
}

TEST_CASE("HybridCfgParser fills in the scheme and accepts its former name")
{
  // the default scheme of each model
  auto qntf = model_configuration({});
  REQUIRE(normalizes(qntf));
  REQUIRE(qntf["parameter"]["scheme"] == "rk3");
  auto kinetic = model_configuration({{"Ns", 1}});
  REQUIRE(normalizes(kinetic));
  REQUIRE(kinetic["parameter"]["scheme"] == "ab3");
  REQUIRE(hybrid::make_model(kinetic["parameter"]).scheme == "ab3");

  // `integrator` is renamed to `scheme`
  auto former = model_configuration({{"integrator", "rk3"}});
  REQUIRE(normalizes(former));
  REQUIRE(former["parameter"]["scheme"] == "rk3");
  REQUIRE_FALSE(former["parameter"].contains("integrator"));

  // not both, and only a scheme of the model
  REQUIRE_FALSE(validates({{"scheme", "rk3"}, {"integrator", "rk3"}}));
  REQUIRE_FALSE(validates({{"scheme", "pcc2"}}));
  REQUIRE_FALSE(validates({{"Ns", 1}, {"scheme", "rk3"}}));
  REQUIRE_FALSE(validates({{"scheme", "ab3"}}));
  REQUIRE_FALSE(validates({{"scheme", 3}}));
}

TEST_CASE("HybridCfgParser fills in the filter passes of the scheme")
{
  const auto passes = [](const nix::json& parameter) {
    auto object = model_configuration(parameter);
    REQUIRE(normalizes(object));
    const auto model = hybrid::make_model(object["parameter"]);
    return std::pair<int, int>{model.moment_filter, model.electric_filter};
  };
  REQUIRE(passes({{"Ns", 1}}) == std::pair{2, 1});
  REQUIRE(passes({{"Ns", 1}, {"scheme", "pcc2"}}) == std::pair{2, 2});
  REQUIRE(passes({{"Ns", 1}, {"scheme", "ab3"}}) == std::pair{2, 1});
  REQUIRE(passes({{"Ns", 1}, {"scheme", "ab3"}, {"moment_filter", 3}, {"electric_filter", 0}}) ==
          std::pair{3, 0});

  REQUIRE_FALSE(validates({{"Ns", 1}, {"moment_filter", -1}}));
  REQUIRE_FALSE(validates({{"Ns", 1}, {"electric_filter", 1.5}}));
  // the two-fluid model has no filter
  REQUIRE_FALSE(validates({{"moment_filter", 2}}));
}

TEST_CASE("HybridCfgParser checks the order of the shape function")
{
  for (int order : {1, 2, 3, 4}) {
    REQUIRE(validates({{"Ns", 1}, {"order", order}}));
  }
  REQUIRE_FALSE(validates({{"Ns", 1}, {"order", 0}}));
  REQUIRE_FALSE(validates({{"Ns", 1}, {"order", 5}}));
  REQUIRE_FALSE(validates({{"Ns", 1}, {"order", 2.0}}));
  // the two-fluid model has no particles
  REQUIRE_FALSE(validates({{"order", 2}}));

  // a chunk is at least as wide as the ghost layer: two cells, and three for orders 3 and 4
  REQUIRE(validates({{"Ns", 1}, {"order", 2}, {"Nx", 16}, {"Cx", 8}}));
  REQUIRE_FALSE(validates({{"Ns", 1}, {"order", 3}, {"Nx", 16}, {"Cx", 8}}));
}

TEST_CASE("HybridCfgParser accepts lp as the former name of di")
{
  auto former = model_configuration({{"lp", 2.0}});
  REQUIRE(normalizes(former));
  REQUIRE(former["parameter"]["di"] == 2.0);
  REQUIRE_FALSE(former["parameter"].contains("lp"));
  REQUIRE(hybrid::make_units(former["parameter"]).di == 2.0);

  REQUIRE_FALSE(validates({{"di", 2.0}, {"lp", 2.0}}));
}

TEST_CASE("HybridCfgParser fills in the mass ratio, which the examples read")
{
  hybrid::HybridCfgParser parser(fixed_length(1.0));

  auto object = configuration(16, 1, 1);
  REQUIRE(parser.validate(object));
  REQUIRE(object["parameter"]["mie"].get<float64>() == 100.0);

  auto given                = configuration(16, 1, 1);
  given["parameter"]["mie"] = 25.0;
  REQUIRE(parser.validate(given));
  REQUIRE(given["parameter"]["mie"].get<float64>() == 25.0);
}

TEST_CASE("HybridCfgParser rejects invalid model parameters")
{
  REQUIRE_FALSE(validates({{"Ns", -1}}));
  REQUIRE_FALSE(validates({{"Ns", 1.5}}));
  REQUIRE_FALSE(validates({{"model", "qntf"}, {"Ns", 2}}));
  REQUIRE_FALSE(validates({{"model", "hybrid"}}));
  REQUIRE_FALSE(validates({{"model", "mhd"}}));
  REQUIRE_FALSE(validates({{"model", 1}}));
  REQUIRE_FALSE(validates({{"integrator", "pcc2"}}));
  REQUIRE_FALSE(validates({{"Ns", 2}, {"integrator", "rk3"}}));
  REQUIRE_FALSE(validates({{"di", 0.0}}));
  REQUIRE_FALSE(validates({{"di", -1.0}}));
  REQUIRE_FALSE(validates({{"lp", 0.0}}));
  REQUIRE_FALSE(validates({{"mie", 0.0}}));
  REQUIRE(validates({{"resistivity", 0.0}}));
  REQUIRE_FALSE(validates({{"resistivity", -0.1}}));
  REQUIRE_FALSE(validates({{"resistivity", "0.1"}}));
  REQUIRE_FALSE(validates({{"cc", 0.0}}));
  REQUIRE_FALSE(validates({{"gamma", 1.0}}));
}

TEST_CASE("Hybrid units give the charge-to-mass ratios of the ion inertial length")
{
  const auto units = hybrid::make_units({{"cc", 1.0e+4}, {"gamma", 5.0 / 3.0}, {"di", 2.0}});
  REQUIRE(units.mie == 100.0);
  REQUIRE(units.ion_charge_to_mass() == 1.0e+4 / 2.0);
  REQUIRE(units.electron_charge_to_mass() == -1.0e+4 * 100.0 / 2.0);

  const auto defaults = hybrid::make_units({{"cc", 3.0}, {"gamma", 2.0}});
  REQUIRE(defaults.di == 1.0);
  REQUIRE(defaults.ion_charge_to_mass() == 3.0);
}

TEST_CASE("HybridCfgParser rejects chunks thinner than the halo")
{
  hybrid::HybridCfgParser parser;
  const auto              validates_grid = [&](int nx, int ny, int cx, int cy) {
    auto object = model_configuration({{"Ny", ny}, {"Cx", cx}, {"Cy", cy}});
    object["parameter"]["Nx"] = nx;
    return parser.validate(object);
  };
  REQUIRE(validates_grid(8, 1, 4, 1));       // 2 cells per chunk; y is ignorable
  REQUIRE(validates_grid(8, 4, 2, 2));       // 4 x 2 cells per chunk
  REQUIRE_FALSE(validates_grid(8, 1, 8, 1)); // 1 cell per chunk in x
  REQUIRE_FALSE(validates_grid(8, 2, 2, 2)); // 1 cell per chunk in y
  REQUIRE_FALSE(validates_grid(8, 1, 1, 2)); // more chunks than cells in y
}

TEST_CASE("Hybrid models choose their scheme")
{
  hybrid::Model qntf;
  qntf.kind = hybrid::ModelKind::Qntf;
  REQUIRE(std::string(hybrid::make_scheme(qntf)->name()) == "rk3");

  hybrid::Model kinetic;
  kinetic.kind = hybrid::ModelKind::Hybrid;
  REQUIRE(std::string(hybrid::make_scheme(kinetic)->name()) == "ab3");

  // a scheme named for the model, and one the model does not have
  kinetic.scheme = "pcc2";
  REQUIRE(std::string(hybrid::make_scheme(kinetic)->name()) == "pcc2");
  kinetic.scheme = "ab3";
  REQUIRE(std::string(hybrid::make_scheme(kinetic)->name()) == "ab3");
  kinetic.scheme = "rk3";
  REQUIRE_THROWS_AS(hybrid::make_scheme(kinetic), std::invalid_argument);
}
