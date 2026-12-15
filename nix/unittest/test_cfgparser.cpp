// -*- C++ -*-

#include "cfgparser.hpp"

#include <catch2/catch_test_macros.hpp>

using namespace nix;

TEST_CASE("Basic")
{
  CfgParser parser;
}

TEST_CASE("get_root returns an isolated copy from a const parser")
{
  CfgParser parser;
  json      configuration = {
      {"application", {{"option", json::object()}}},
      {"diagnostic", json::array()},
      {"parameter",
            {{"Nx", 16},
             {"Ny", 16},
             {"Nz", 16},
             {"Cx", 4},
             {"Cy", 4},
             {"Cz", 4},
             {"delt", 1.0},
             {"delh", 1.0}}},
  };
  parser.overwrite(configuration);

  const CfgParser& const_parser = parser;
  json             root_copy    = const_parser.get_root();
  root_copy["parameter"]["Nx"]  = 32;

  REQUIRE(const_parser.get_root() == configuration);
  REQUIRE(const_parser.get_root()["parameter"]["Nx"] == 16);
}

TEST_CASE("check_mandatory_sections")
{
  CfgParser parser;

  SECTION("successful")
  {
    json root = {{"application", 0}, {"diagnostic", 0}, {"parameter", 0}};

    REQUIRE(parser.check_mandatory_sections(root) == true);
  }

  SECTION("application is missing")
  {
    json root = {{"diagnostic", 0}, {"parameter", 0}};

    REQUIRE(parser.check_mandatory_sections(root) == false);
  }

  SECTION("diagnostic is missing")
  {
    json root = {{"application", 0}, {"parameter", 0}};

    REQUIRE(parser.check_mandatory_sections(root) == false);
  }

  SECTION("parameter is missing")
  {
    json root = {{"application", 0}, {"diagnostic", 0}};

    REQUIRE(parser.check_mandatory_sections(root) == false);
  }
}

TEST_CASE("check_mandatory_parameters")
{
  CfgParser parser;

  json parameter = {
      {"Nx", 16}, {"Ny", 16}, {"Nz", 16},    {"Cx", 4},
      {"Cy", 4},  {"Cz", 4},  {"delt", 1.0}, {"delh", 1.0},
  };

  SECTION("successful")
  {
    REQUIRE(parser.check_mandatory_parameters(parameter) == true);
  }

  SECTION("missing something")
  {
    auto check_parameter_with_removed_item([&](const std::string key) {
      auto tmp = parameter;
      tmp.erase(key);
      return parser.check_mandatory_parameters(tmp);
    });

    REQUIRE(check_parameter_with_removed_item("Nx") == false);
    REQUIRE(check_parameter_with_removed_item("Cx") == false);
    REQUIRE(check_parameter_with_removed_item("delt") == false);
    REQUIRE(check_parameter_with_removed_item("delh") == false);
  }
}

TEST_CASE("fill_default_parameters")
{
  CfgParser parser;

  json parameter = {{"Nx", 16}, {"Cx", 4}, {"delt", 1.0}, {"delh", 1.0}};

  SECTION("cells and chunks along y and z default to 1")
  {
    parser.fill_default_parameters(parameter);
    for (auto key : {"Ny", "Nz", "Cy", "Cz"}) {
      REQUIRE(parameter[key].get<int>() == 1);
    }
    REQUIRE(parser.check_mandatory_parameters(parameter) == true);
    REQUIRE(parser.check_dimensions(parameter) == true);
  }

  SECTION("given values are kept")
  {
    parameter["Ny"] = 8;
    parameter["Cz"] = 2;
    parser.fill_default_parameters(parameter);
    REQUIRE(parameter["Ny"].get<int>() == 8);
    REQUIRE(parameter["Cz"].get<int>() == 2);
    REQUIRE(parameter["Nz"].get<int>() == 1);
    REQUIRE(parameter["Cy"].get<int>() == 1);
  }
}

TEST_CASE("check_dimensions")
{
  CfgParser parser;

  SECTION("successful")
  {
    json parameter = json::array({
        // 0
        {
            {"Nx", 2},
            {"Ny", 2},
            {"Nz", 2},
            {"Cx", 1},
            {"Cy", 1},
            {"Cz", 1},
        },
        // 1
        {
            {"Nx", 8},
            {"Ny", 8},
            {"Nz", 8},
            {"Cx", 2},
            {"Cy", 2},
            {"Cz", 2},
        },
        // 2
        {
            {"Nx", 8},
            {"Ny", 8},
            {"Nz", 8},
            {"Cx", 1},
            {"Cy", 1},
            {"Cz", 8},
        },
    });

    REQUIRE(parser.check_dimensions(parameter[0]) == true);
    REQUIRE(parser.check_dimensions(parameter[1]) == true);
    REQUIRE(parser.check_dimensions(parameter[2]) == true);
  }

  SECTION("failure")
  {
    json parameter = json::array({
        // 0
        {
            {"Nx", 8},
            {"Ny", 8},
            {"Nz", 8},
            {"Cx", 3},
            {"Cy", 1},
            {"Cz", 1},
        },
        // 1
        {
            {"Nx", 8},
            {"Ny", 8},
            {"Nz", 8},
            {"Cx", 1},
            {"Cy", 3},
            {"Cz", 1},
        },
        // 2
        {
            {"Nx", 8},
            {"Ny", 8},
            {"Nz", 8},
            {"Cx", 1},
            {"Cy", 3},
            {"Cz", 1},
        },
    });

    REQUIRE(parser.check_dimensions(parameter[0]) == false);
    REQUIRE(parser.check_dimensions(parameter[1]) == false);
    REQUIRE(parser.check_dimensions(parameter[2]) == false);
  }
}

TEST_CASE("check_application_options")
{
  CfgParser parser;

  SECTION("Gilbert is the default")
  {
    json option = json::object();
    REQUIRE(parser.check_application_options(option));
  }

  SECTION("valid first axes")
  {
    for (const char* axis : {"x", "y", "z"}) {
      json option = {{"sfc_first_axis", axis}};
      REQUIRE(parser.check_application_options(option));
    }
  }

  SECTION("invalid first axis")
  {
    json option = {{"sfc_first_axis", "time"}};
    REQUIRE_FALSE(parser.check_application_options(option));
  }

  SECTION("valid MPI thread modes")
  {
    for (const char* mode : {"auto", "multiple", "funneled"}) {
      json option = {{"mpi_thread_mode", mode}};
      REQUIRE(parser.check_application_options(option));
    }
  }

  SECTION("invalid MPI thread mode")
  {
    json option = {{"mpi_thread_mode", "serialized"}};
    REQUIRE_FALSE(parser.check_application_options(option));
  }

  SECTION("MPI thread mode must be a string")
  {
    json option = {{"mpi_thread_mode", 0}};
    REQUIRE_FALSE(parser.check_application_options(option));
  }

  SECTION("first axis must be a string")
  {
    json option = {{"sfc_first_axis", 0}};
    REQUIRE_FALSE(parser.check_application_options(option));
  }

  SECTION("option section must be a table")
  {
    json scalar = 0;
    json array  = json::array();
    REQUIRE_FALSE(parser.check_application_options(scalar));
    REQUIRE_FALSE(parser.check_application_options(array));
  }

  SECTION("full configuration rejects an invalid axis")
  {
    json configuration = {
        {"application", {{"option", {{"sfc_first_axis", "time"}}}}},
        {"diagnostic", json::array()},
        {"parameter",
         {{"Nx", 16},
          {"Ny", 16},
          {"Nz", 16},
          {"Cx", 4},
          {"Cy", 4},
          {"Cz", 4},
          {"delt", 1.0},
          {"delh", 1.0}}},
    };
    REQUIRE_FALSE(parser.validate(configuration));
  }
}

TEST_CASE("check_checkpoint_configuration")
{
  CfgParser parser;

  SECTION("disabled by zero interval")
  {
    json checkpoint = {{"interval", 0.0}};
    REQUIRE(parser.check_checkpoint_configuration(checkpoint));
  }

  SECTION("positive interval and prefix")
  {
    json checkpoint = {{"interval", 3600.0}, {"prefix", "checkpoint"}};
    REQUIRE(parser.check_checkpoint_configuration(checkpoint));
  }

  SECTION("interval must be a finite non-negative number")
  {
    json negative_interval = {{"interval", -1.0}};
    json string_interval   = {{"interval", "3600"}};
    REQUIRE_FALSE(parser.check_checkpoint_configuration(negative_interval));
    REQUIRE_FALSE(parser.check_checkpoint_configuration(string_interval));
  }

  SECTION("prefix must be a non-empty string")
  {
    json empty_prefix   = {{"prefix", ""}};
    json numeric_prefix = {{"prefix", 0}};
    REQUIRE_FALSE(parser.check_checkpoint_configuration(empty_prefix));
    REQUIRE_FALSE(parser.check_checkpoint_configuration(numeric_prefix));
  }
}

TEST_CASE("check_adios_configuration")
{
  CfgParser parser;

  SECTION("scalar parameters")
  {
    json adios = {
        {"AsyncWrite", false},
        {"NumSubFiles", 4},
        {"MaxShmSize", "1GB"},
        {"steps_per_segment", 10},
    };
    REQUIRE(parser.check_adios_configuration(adios));
  }

  SECTION("steps per segment must be a non-negative integer")
  {
    json negative_steps   = {{"steps_per_segment", -1}};
    json fractional_steps = {{"steps_per_segment", 1.5}};
    json string_steps     = {{"steps_per_segment", "10"}};
    REQUIRE_FALSE(parser.check_adios_configuration(negative_steps));
    REQUIRE_FALSE(parser.check_adios_configuration(fractional_steps));
    REQUIRE_FALSE(parser.check_adios_configuration(string_steps));
  }

  SECTION("configuration tables and fixed engine are validated")
  {
    json invalid_engine     = {{"engine", 5}};
    json invalid_parameters = {{"Shape", json::array({1, 2})}};
    json nested_parameters  = {{"parameters", {{"AsyncWrite", false}}}};
    REQUIRE_FALSE(parser.check_adios_configuration(invalid_engine));
    REQUIRE_FALSE(parser.check_adios_configuration(invalid_parameters));
    REQUIRE_FALSE(parser.check_adios_configuration(nested_parameters));
  }
}

TEST_CASE("check_io_mode")
{
  CfgParser parser;

  json mpiio = "mpiio";
  json posix = "posix";
  json adios = "adios";
  json other = "unknown";
  REQUIRE(parser.check_io_mode(mpiio));
  REQUIRE(parser.check_io_mode(posix));
  REQUIRE(parser.check_io_mode(adios));
  REQUIRE_FALSE(parser.check_io_mode(other));
}

TEST_CASE("parse_file")
{
  CfgParser   parser;
  std::string filename;
  std::string content;

  SECTION("json")
  {
    filename = "test_cfgparser.json";
    content  = R"(
    {
      "application": {
        "rebalance": {},
        "log": {}
      },
      "diagnostic": [
        {},
        {},
        {}
      ],
      "parameter": {
          "Nx": 16,
          "Ny": 16,
          "Nz": 16,
          "Cx": 4,
          "Cy": 4,
          "Cz": 4,
          "delt": 1.0,
          "delh": 1.0
      }
    }
    )";
  }
  SECTION("toml")
  {
    filename = "test_cfgparser.toml";
    content  = R"(
    [application]
    [application.rebalance]
    [application.log]

    [[diagnostic]]
    [[diagnostic]]
    [[diagnostic]]

    [parameter]
    Nx = 16
    Ny = 16
    Nz = 16
    Cx = 4
    Cy = 4
    Cz = 4
    delt = 1.0
    delh = 1.0
    )";
  }

  // save
  {
    std::ofstream ofs(filename);
    ofs << content;
  }

  REQUIRE(parser.parse_file(filename) == true);

  // cleanup
  std::filesystem::remove(filename);
}
