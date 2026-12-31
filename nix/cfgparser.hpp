// -*- C++ -*-
#ifndef _CFGPARSER_HPP_
#define _CFGPARSER_HPP_

#include "debug.hpp"
#include "nix.hpp"
#include "sfc.hpp"

NIX_NAMESPACE_BEGIN

class CfgParser
{
protected:
  json        root;
  std::string config_dir;

  json toml_to_json(const toml::value& toml_data)
  {
    json result;

    if (toml_data.is_table()) {
      for (const auto& [key, value] : toml_data.as_table()) {
        result[key] = toml_to_json(value);
      }
    } else if (toml_data.is_array()) {
      for (const auto& elem : toml_data.as_array()) {
        result.push_back(toml_to_json(elem));
      }
    } else if (toml_data.is_boolean()) {
      result = toml_data.as_boolean();
    } else if (toml_data.is_integer()) {
      result = toml_data.as_integer();
    } else if (toml_data.is_floating()) {
      result = toml_data.as_floating();
    } else if (toml_data.is_string()) {
      result = toml_data.as_string();
    }

    return result;
  }

public:
  virtual ~CfgParser() = default;

  json get_root() const
  {
    return root;
  }

  json get_application()
  {
    return root["application"];
  }

  json get_parameter()
  {
    return root["parameter"];
  }

  json get_diagnostic()
  {
    return root["diagnostic"];
  }

  std::string get_config_dir() const
  {
    return config_dir;
  }

  virtual int get_Nx()
  {
    return root["parameter"]["Nx"].get<int>();
  }

  virtual int get_Ny()
  {
    return root["parameter"]["Ny"].get<int>();
  }

  virtual int get_Nz()
  {
    return root["parameter"]["Nz"].get<int>();
  }

  virtual int get_Cx()
  {
    return root["parameter"]["Cx"].get<int>();
  }

  virtual int get_Cy()
  {
    return root["parameter"]["Cy"].get<int>();
  }

  virtual int get_Cz()
  {
    return root["parameter"]["Cz"].get<int>();
  }

  virtual float64 get_delt()
  {
    return root["parameter"]["delt"].get<float64>();
  }

  virtual float64 get_delx()
  {
    return root["parameter"]["delh"].get<float64>();
  }

  virtual float64 get_dely()
  {
    return root["parameter"]["delh"].get<float64>();
  }

  virtual float64 get_delz()
  {
    return root["parameter"]["delh"].get<float64>();
  }

  bool parse_file(std::string filename, bool exit_on_error = true)
  {
    namespace fs = std::filesystem;

    fs::path    path(filename);
    std::string ext = path.extension().string();
    config_dir      = fs::absolute(path).parent_path().string();

    if (ext == ".json") {
      std::ifstream ifs(filename.c_str());
      root = json::parse(ifs, nullptr, true, true);
    } else if (ext == ".toml") {
      root = toml_to_json(toml::parse(filename));
    } else {
      std::cerr << fmt::format("Unknown file extension `{}`\n", ext);
      exit(1);
    }

    bool status = validate(root);

    if (status == false && exit_on_error == true) {
      std::cerr << fmt::format("Failed to parse `{}`\n", filename);
      exit(1);
    }

    return status;
  }

  void overwrite(json& object)
  {
    assert(validate(object) == true);

    root = object;
  }

  virtual bool validate(json& object)
  {
    bool status = true;

    status = status & check_mandatory_sections(object);

    // check the optional application options without changing the configuration
    if (object["application"].contains("option") &&
        object["application"]["option"].is_null() == false) {
      status = status & check_application_options(object["application"]["option"]);
    }

    if (object["application"].contains("checkpoint") &&
        object["application"]["checkpoint"].is_null() == false) {
      status = status & check_checkpoint_configuration(object["application"]["checkpoint"]);
    }

    if (object["application"].contains("iomode") &&
        object["application"]["iomode"].is_null() == false) {
      status = status & check_io_mode(object["application"]["iomode"]);
    }

    if (object["application"].contains("adios") &&
        object["application"]["adios"].is_null() == false) {
      status = status & check_adios_configuration(object["application"]["adios"]);
    }

    // check the parameter section
    if (object["parameter"].is_null() == false) {
      fill_default_parameters(object["parameter"]);
      status = status & check_mandatory_parameters(object["parameter"]);
      status = status & check_dimensions(object["parameter"]);
    } else {
      status = status & false;
    }

    return status;
  }

  virtual bool check_mandatory_sections(json& object)
  {
    bool status = true;

    std::vector<std::string> mandatory_sections = {"application", "diagnostic", "parameter"};

    for (auto section : mandatory_sections) {
      if (object[section].is_null()) {
        std::cerr << fmt::format("Configuration misses `{}` section\n", section);
        status = false;
      }
    }

    return status;
  }

  virtual bool check_application_options(json& option)
  {
    if (option.is_object() == false) {
      std::cerr << "`application.option` must be a table\n";
      return false;
    }

    if (option.contains("sfc_first_axis")) {
      if (option["sfc_first_axis"].is_string() == false) {
        std::cerr << "`sfc_first_axis` must be one of: x, y, z\n";
        return false;
      }

      std::string axis = option["sfc_first_axis"].get<std::string>();
      if (sfc::parse_axis(axis) == sfc::SfcAxis::None) {
        std::cerr << fmt::format("Unknown `sfc_first_axis`: {}\n", axis);
        return false;
      }
    }

    if (option.contains("mpi_thread_mode")) {
      if (option["mpi_thread_mode"].is_string() == false) {
        std::cerr << "`mpi_thread_mode` must be one of: auto, multiple, funneled\n";
        return false;
      }

      std::string mode = option["mpi_thread_mode"].get<std::string>();
      if (mode != "auto" && mode != "multiple" && mode != "funneled") {
        std::cerr << fmt::format("Unknown `mpi_thread_mode`: {}\n", mode);
        return false;
      }
    }

    return true;
  }

  virtual bool check_checkpoint_configuration(json& checkpoint)
  {
    if (checkpoint.is_object() == false) {
      std::cerr << "`application.checkpoint` must be a table\n";
      return false;
    }

    if (checkpoint.contains("interval")) {
      if (checkpoint["interval"].is_number() == false) {
        std::cerr << "`application.checkpoint.interval` must be a number\n";
        return false;
      }

      const float64 interval = checkpoint["interval"].get<float64>();
      if (std::isfinite(interval) == false || interval < 0.0) {
        std::cerr << "`application.checkpoint.interval` must be finite and non-negative\n";
        return false;
      }
    }

    if (checkpoint.contains("prefix")) {
      if (checkpoint["prefix"].is_string() == false ||
          checkpoint["prefix"].get<std::string>().empty()) {
        std::cerr << "`application.checkpoint.prefix` must be a non-empty string\n";
        return false;
      }
    }

    return true;
  }

  virtual bool check_io_mode(json& iomode)
  {
    if (iomode.is_string() == false) {
      std::cerr << "`application.iomode` must be one of: mpiio, posix, adios\n";
      return false;
    }

    const std::string mode = iomode.get<std::string>();
    if (mode != "mpiio" && mode != "posix" && mode != "adios") {
      std::cerr << fmt::format("Unknown `application.iomode`: {}\n", mode);
      return false;
    }
    return true;
  }

  virtual bool check_adios_configuration(json& adios)
  {
    if (adios.is_object() == false) {
      std::cerr << "`application.adios` must be a table\n";
      return false;
    }

    if (adios.contains("engine")) {
      std::cerr << "`application.adios.engine` is not configurable; ADIOS2 always uses BP5\n";
      return false;
    }

    if (adios.contains("steps_per_segment")) {
      if (adios["steps_per_segment"].is_number_integer() == false ||
          adios["steps_per_segment"].get<std::int64_t>() < 0) {
        std::cerr << "`application.adios.steps_per_segment` must be a non-negative integer\n";
        return false;
      }
    }

    for (auto it = adios.begin(); it != adios.end(); ++it) {
      if (it.value().is_string() == false && it.value().is_boolean() == false &&
          it.value().is_number() == false) {
        std::cerr << fmt::format("`application.adios.{}` must be a scalar value\n", it.key());
        return false;
      }
    }

    return true;
  }

  /// the number of cells and chunks along y and z default to 1 (a 1D or 2D run)
  virtual void fill_default_parameters(json& parameter)
  {
    for (auto key : {"Ny", "Nz", "Cy", "Cz"}) {
      if (parameter.is_object() && parameter.contains(key) == false) {
        parameter[key] = 1;
      }
    }
  }

  virtual bool check_mandatory_parameters(json& parameter)
  {
    bool status = true;

    std::vector<std::string> mandatory_parameters = {"Nx", "Cx", "delt", "delh"};

    for (auto key : mandatory_parameters) {
      if (parameter[key].is_null()) {
        std::cerr << fmt::format("Configuration misses `{}` parameter\n", key);
        status = false;
      }
    }

    return status;
  }

  virtual bool check_dimensions(json& parameter)
  {
    int  nx     = parameter.value("Nx", 1);
    int  ny     = parameter.value("Ny", 1);
    int  nz     = parameter.value("Nz", 1);
    int  cx     = parameter.value("Cx", 1);
    int  cy     = parameter.value("Cy", 1);
    int  cz     = parameter.value("Cz", 1);
    bool status = (nz % cz == 0) && (ny % cy == 0) && (nx % cx == 0);

    if (status == false) {
      std::cerr << fmt::format("Number of grid must be divisible by number of chunk\n");
      std::cerr << fmt::format("Nx, Ny, Nz = [{:4d}, {:4d}, {:4d}]\n", nx, ny, nz);
      std::cerr << fmt::format("Cx, Cy, Cz = [{:4d}, {:4d}, {:4d}]\n", cx, cy, cz);
    }

    return status;
  }
};

NIX_NAMESPACE_END

#endif
