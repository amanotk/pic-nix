// -*- C++ -*-
///
/// @brief Compare two Hybrid outputs of the same step
///
/// Usage:
///
///   hybrid_compare_output <dir_a> <dir_b> <step> [--rtol R | --fixed-rtol R] [--diag NAME]...
///
/// Each directory is the base directory of a run (e.g. `data`), holding the diagnostics to
/// compare: `<diag>/<step>.json` and its raw data file. By default these are `field` and
/// `fluid`, written by hybrid::FieldDiag and hybrid::FluidDiag; each `--diag NAME` replaces
/// the default list by the prefixes given (e.g. `--diag particle`). Every dataset must have
/// the same shape in both outputs, and every element must satisfy
///
///   |a - b| <= rtol * max(|a|)
///
/// where the maximum runs over the dataset. The default `rtol = 0` requires bitwise-identical
/// values. Setting the environment variable `HYBRID_COMPARE_EXACT=1` forces `rtol = 0`, except
/// for `--fixed-rtol R`, which sets rtol for outputs that cannot agree bitwise (e.g. runs with
/// different Ohm's law solvers). Any non-finite value fails the comparison. The last column of the
/// particle datasets `upNN` [Np, 7] and the datasets `upNN_id` [Np] hold 64-bit integer IDs, which
/// must always be identical.
///
/// Exit status: 0 if the outputs match, 1 if they differ, 2 on a usage or I/O error.
///
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using json = nlohmann::ordered_json;

struct DiagOutput {
  json                                       meta;
  std::map<std::string, json>                dataset;
  std::map<std::string, std::vector<double>> values;
};

int32_t host_endian_flag()
{
  union {
    int32_t flag;
    uint8_t byte[4] = {1, 0, 0, 0};
  } endian_flag;
  return endian_flag.flag;
}

std::string format_step(int step)
{
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%08d", step);
  return buffer;
}

/// whether a dataset holds only particle IDs, next to the particles of single precision
bool is_id_dataset(const std::string& name)
{
  const std::string suffix = "_id";
  return name.size() > suffix.size() &&
         name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

DiagOutput load_diag_output(const std::string& dirname, int step)
{
  DiagOutput    output;
  std::string   fn_json = dirname + "/" + format_step(step) + ".json";
  std::ifstream ifs_json(fn_json);

  if (!ifs_json) {
    throw std::runtime_error("cannot open " + fn_json);
  }

  json root     = json::parse(ifs_json);
  output.meta   = root.at("meta");
  int32_t flag  = output.meta.at("endian").get<int32_t>();
  int     mstep = output.meta.at("step").get<int>();

  if (flag != host_endian_flag()) {
    throw std::runtime_error(fn_json + ": endianness differs from this host");
  }
  if (mstep != step) {
    throw std::runtime_error(fn_json + ": metadata step " + std::to_string(mstep) +
                             " does not match the requested step");
  }

  std::string   fn_data = dirname + "/" + output.meta.at("rawfile").get<std::string>();
  std::ifstream ifs_data(fn_data, std::ios::binary);

  if (!ifs_data) {
    throw std::runtime_error("cannot open " + fn_data);
  }

  for (auto& [name, entry] : root.at("dataset").items()) {
    // 64-bit integers (IDs) keep their bits, as in the last column of the particle datasets
    const std::string datatype = entry.at("datatype").get<std::string>();
    const bool        is_id    = datatype == "i8" && is_id_dataset(name);
    if (datatype != "f8" && datatype != "f4" && !is_id) {
      throw std::runtime_error(fn_json + ": unexpected type " + datatype + " of dataset " + name);
    }
    const size_t width = datatype == "f4" ? sizeof(float) : sizeof(double);

    size_t offset = entry.at("offset").get<size_t>();
    size_t size   = entry.at("size").get<size_t>();
    size_t count  = 1;
    for (auto& dim : entry.at("shape")) {
      count *= dim.get<size_t>();
    }
    if (count * width != size) {
      throw std::runtime_error(fn_json + ": dataset " + name + " size does not match its shape");
    }

    std::vector<double> buffer(count);
    ifs_data.seekg(static_cast<std::streamoff>(offset));
    if (datatype == "f4") {
      std::vector<float> single(count);
      ifs_data.read(reinterpret_cast<char*>(single.data()), static_cast<std::streamsize>(size));
      std::copy(single.begin(), single.end(), buffer.begin());
    } else {
      ifs_data.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(size));
    }
    if (!ifs_data) {
      throw std::runtime_error(fn_data + ": cannot read dataset " + name);
    }

    output.dataset[name] = entry;
    output.values[name]  = std::move(buffer);
  }

  return output;
}

bool compare_dataset(const std::string& name, const std::vector<double>& a,
                     const std::vector<double>& b, double rtol)
{
  double max_abs  = 0.0;
  double max_diff = 0.0;
  size_t num_diff = 0;
  size_t worst    = 0;
  bool   finite   = true;

  for (size_t i = 0; i < a.size(); i++) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      finite = false;
      continue;
    }
    max_abs = std::max(max_abs, std::abs(a[i]));
  }

  for (size_t i = 0; i < a.size(); i++) {
    double diff = std::abs(a[i] - b[i]);
    if (a[i] != b[i]) {
      num_diff++;
    }
    if (diff > max_diff) {
      max_diff = diff;
      worst    = i;
    }
  }

  double threshold = rtol * max_abs;
  bool   status    = finite && (rtol == 0.0 ? num_diff == 0 : max_diff <= threshold);

  std::cout << (status ? "  ok    " : "  FAIL  ") << name << ": " << a.size() << " values, "
            << num_diff << " differ, max |diff| = " << max_diff << ", max |a| = " << max_abs;
  if (rtol > 0.0) {
    std::cout << ", threshold = " << threshold;
  }
  if (!finite) {
    std::cout << ", non-finite values present";
  }
  if (num_diff > 0) {
    auto precision = std::cout.precision(17);
    std::cout << ", worst at flat index " << worst << " (" << a[worst] << " vs " << b[worst] << ")";
    std::cout.precision(precision);
  }
  std::cout << std::endl;

  return status;
}

/// whether a dataset holds particles, with the ID in the last column
bool is_particle_dataset(const std::string& name, const json& entry)
{
  const auto& shape = entry.at("shape");
  return name.rfind("up", 0) == 0 && shape.size() == 2 && shape[1].get<int>() == 7;
}

/// compare the IDs of two particle datasets and set them to zero, since the value of an ID as a
/// floating-point number has no meaning (a negative ID, that of a tracker particle, is a NaN);
/// the ID is the last of the width values of a particle. Datasets without particles fail, since
/// they would compare nothing
bool compare_particle_id(const std::string& name, std::vector<double>& a, std::vector<double>& b,
                         size_t width)
{
  size_t num_diff   = 0;
  size_t num_marked = 0;

  if (a.empty()) {
    std::cout << "  FAIL  " << name << ": no particles" << std::endl;
    return false;
  }

  for (size_t i = width - 1; i < a.size(); i += width) {
    int64_t id_a = 0;
    int64_t id_b = 0;
    std::memcpy(&id_a, &a[i], sizeof(id_a));
    std::memcpy(&id_b, &b[i], sizeof(id_b));
    num_diff += id_a != id_b ? 1 : 0;
    num_marked += id_a < 0 ? 1 : 0;
    a[i] = 0;
    b[i] = 0;
  }

  std::cout << (num_diff == 0 ? "  ok    " : "  FAIL  ") << name << ": " << a.size() / width
            << " particle IDs (" << num_marked << " negative), " << num_diff << " differ"
            << std::endl;

  return num_diff == 0;
}

/// compare one diagnostic of the two outputs: 0 if they match, 1 if they differ, 2 on an error
int compare_diag(const std::string& dir_a, const std::string& dir_b, int step, double rtol)
{
  DiagOutput a;
  DiagOutput b;

  try {
    a = load_diag_output(dir_a, step);
    b = load_diag_output(dir_b, step);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 2;
  }

  std::cout << "comparing step " << step << ": " << dir_a << " vs " << dir_b;
  if (rtol == 0.0) {
    std::cout << " (bitwise)" << std::endl;
  } else {
    std::cout << " (rtol = " << rtol << ")" << std::endl;
  }

  bool status = true;

  if (a.meta.contains("chunk_id_range") && b.meta.contains("chunk_id_range") &&
      a.meta["chunk_id_range"] != b.meta["chunk_id_range"]) {
    std::cout << "  FAIL  chunk_id_range differs: " << a.meta["chunk_id_range"] << " vs "
              << b.meta["chunk_id_range"] << std::endl;
    status = false;
  }

  for (auto& [name, entry] : a.dataset) {
    if (b.dataset.count(name) == 0) {
      std::cout << "  FAIL  " << name << ": missing from " << dir_b << std::endl;
      status = false;
      continue;
    }
    if (entry.at("shape") != b.dataset[name].at("shape")) {
      std::cout << "  FAIL  " << name << ": shape " << entry.at("shape") << " vs "
                << b.dataset[name].at("shape") << std::endl;
      status = false;
      continue;
    }
    if (is_particle_dataset(name, entry)) {
      status = compare_particle_id(name, a.values[name], b.values[name], 7) && status;
    } else if (is_id_dataset(name)) {
      status = compare_particle_id(name, a.values[name], b.values[name], 1) && status;
      continue;
    }
    status = compare_dataset(name, a.values[name], b.values[name], rtol) && status;
  }

  for (auto& [name, entry] : b.dataset) {
    if (a.dataset.count(name) == 0) {
      std::cout << "  FAIL  " << name << ": missing from " << dir_a << std::endl;
      status = false;
    }
  }

  return status ? 0 : 1;
}

void print_usage()
{
  std::cerr << "usage: hybrid_compare_output <dir_a> <dir_b> <step> [--rtol R | --fixed-rtol R] "
               "[--diag NAME]..."
            << std::endl;
}
} // namespace

int main(int argc, char** argv)
{
  if (argc < 4 || argc % 2 != 0) {
    print_usage();
    return 2;
  }

  std::string              dir_a = argv[1];
  std::string              dir_b = argv[2];
  int                      step  = 0;
  double                   rtol  = 0.0;
  bool                     fixed = false; ///< rtol is not forced to zero by HYBRID_COMPARE_EXACT
  std::vector<std::string> diags;

  try {
    step = std::stoi(argv[3]);
    for (int i = 4; i < argc; i += 2) {
      if (i + 1 >= argc) {
        print_usage();
        return 2;
      }
      if (std::strcmp(argv[i], "--rtol") == 0) {
        rtol = std::stod(argv[i + 1]);
      } else if (std::strcmp(argv[i], "--fixed-rtol") == 0) {
        rtol  = std::stod(argv[i + 1]);
        fixed = true;
      } else if (std::strcmp(argv[i], "--diag") == 0) {
        diags.push_back(argv[i + 1]);
      } else {
        print_usage();
        return 2;
      }
    }
  } catch (const std::exception& e) {
    print_usage();
    return 2;
  }

  if (diags.empty()) {
    diags = {"field", "fluid"};
  }

  const char* exact = std::getenv("HYBRID_COMPARE_EXACT");
  if (exact != nullptr && std::string(exact) == "1" && !fixed) {
    rtol = 0.0;
  }
  if (rtol < 0.0) {
    print_usage();
    return 2;
  }

  int result = 0;
  for (const auto& diag : diags) {
    result = std::max(result, compare_diag(dir_a + "/" + diag, dir_b + "/" + diag, step, rtol));
  }

  return result;
}
