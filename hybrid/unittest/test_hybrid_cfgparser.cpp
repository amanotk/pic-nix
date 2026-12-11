// -*- C++ -*-
#include "hybrid_cfgparser.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cmath>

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
