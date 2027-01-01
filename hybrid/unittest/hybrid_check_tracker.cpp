// -*- C++ -*-
///
/// @brief Check the tracker particles of a Hybrid run
///
/// Usage:
///
///   hybrid_check_tracker <dir> <last_step>
///
/// <dir> is the base directory of a run of config/hybrid/beam*.toml, which writes every particle
/// (`particle` with fraction = 1, before the particles are marked at step 0) and the tracker
/// particles (`tracker`) of species 0 at every step. The tracker particles of step 0 must be those
/// of the selection in the configuration, and at every step up to <last_step> the tracker output
/// must have exactly the rows of the same particles in the particle output, in the same order. The
/// output of single precision (prefix `tracker_single`) must have the same particles and fields,
/// rounded to 32 bits, with the same 64-bit IDs.
///
/// Exit status: 0 if the output is as expected, 1 if not, 2 on a usage or I/O error.
///
#include "nix/diag/particle_selector.hpp"

#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using Row = std::array<double, nix::Particle::Nc>;

/// values of a dataset of one step, of the type T stored in the file as datatype
template <typename T>
std::vector<T> load_dataset(const std::string& dirname, int step, const std::string& name,
                            const std::string& datatype)
{
  const std::string fn_json = dirname + "/" + nix::format_step(step) + ".json";
  std::ifstream     ifs_json(fn_json);
  if (!ifs_json) {
    throw std::runtime_error("cannot open " + fn_json);
  }

  const auto root  = nix::json::parse(ifs_json);
  const auto entry = root.at("dataset").at(name);
  if (entry.at("datatype").get<std::string>() != datatype) {
    throw std::runtime_error(fn_json + ": dataset " + name + " is not " + datatype);
  }
  std::vector<T> values(entry.at("size").get<size_t>() / sizeof(T));

  const std::string fn_data = dirname + "/" + root.at("meta").at("rawfile").get<std::string>();
  std::ifstream     ifs_data(fn_data, std::ios::binary);
  ifs_data.seekg(static_cast<std::streamoff>(entry.at("offset").get<size_t>()));
  ifs_data.read(reinterpret_cast<char*>(values.data()),
                static_cast<std::streamsize>(values.size() * sizeof(T)));
  if (!ifs_data) {
    throw std::runtime_error("cannot read " + fn_data);
  }
  return values;
}

/// rows of the dataset up00 of one step
std::vector<Row> load_particles(const std::string& dirname, int step)
{
  return load_dataset<Row>(dirname, step, "up00", "f8");
}

/// whether the output of single precision has the values of the output of double precision
bool check_single(const std::string& dir, int step, const std::vector<Row>& tracker)
{
  const auto eb        = load_dataset<double>(dir + "/tracker", step, "eb00", "f8");
  const auto xu_single = load_dataset<float>(dir + "/tracker_single", step, "up00", "f4");
  const auto eb_single = load_dataset<float>(dir + "/tracker_single", step, "eb00", "f4");
  const auto id_single = load_dataset<nix::int64>(dir + "/tracker_single", step, "up00_id", "i8");

  const size_t n = tracker.size();
  if (eb.size() != 6 * n || xu_single.size() != 6 * n || eb_single.size() != 6 * n ||
      id_single.size() != n) {
    return false;
  }
  for (size_t i = 0; i < n; i++) {
    if (id_single[i] != nix::get_particle_id(tracker[i].data())) {
      return false;
    }
    for (size_t c = 0; c < 6; c++) {
      if (xu_single[6 * i + c] != static_cast<float>(tracker[i][c]) ||
          eb_single[6 * i + c] != static_cast<float>(eb[6 * i + c])) {
        return false;
      }
    }
  }
  return true;
}

/// the same position and velocity, and the same ID except for the mark
bool is_same_particle(const Row& a, const Row& b)
{
  return std::memcmp(a.data(), b.data(), 6 * sizeof(double)) == 0 &&
         std::abs(nix::get_particle_id(a.data())) == std::abs(nix::get_particle_id(b.data()));
}
} // namespace

int main(int argc, char** argv)
{
  if (argc != 3) {
    std::cerr << "usage: hybrid_check_tracker <dir> <last_step>" << std::endl;
    return 2;
  }

  try {
    const std::string dir       = argv[1];
    const int         last_step = std::stoi(argv[2]);

    // the selection of pickup_tracker in the configuration
    const nix::ParticleSelector is_selected(nix::json{{"xmin", 0.25}, {"fraction", 0.5}});

    std::set<nix::int64> tracked;
    for (const auto& row : load_particles(dir + "/particle", 0)) {
      // an ID of zero cannot be marked
      if (is_selected(row.data()) && nix::get_particle_id(row.data()) != 0) {
        tracked.insert(nix::get_particle_id(row.data()));
      }
    }

    bool status = tracked.empty() == false;
    for (int step = 0; step <= last_step; step++) {
      std::vector<Row> expected;
      for (const auto& row : load_particles(dir + "/particle", step)) {
        if (tracked.count(std::abs(nix::get_particle_id(row.data()))) > 0) {
          expected.push_back(row);
        }
      }

      const auto tracker = load_particles(dir + "/tracker", step);

      bool match = expected.size() == tracked.size() && tracker.size() == expected.size();
      for (size_t i = 0; match && i < tracker.size(); i++) {
        match = nix::is_tracker_particle(tracker[i].data()) &&
                is_same_particle(tracker[i], expected[i]);
      }
      match = match && check_single(dir, step, tracker);
      std::cout << (match ? "  ok    " : "  FAIL  ") << "step " << step << ": " << tracker.size()
                << " tracker particles, " << tracked.size() << " selected" << std::endl;
      status = match && status;
    }
    return status ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 2;
  }
}
