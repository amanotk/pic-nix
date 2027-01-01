// -*- C++ -*-
///
/// @brief Check the block averages of the field and fluid diagnostics of a Hybrid run
///
/// Usage:
///
///   hybrid_check_decimate <dir> <step> <decimate>
///
/// <dir> is the base directory of a run that writes `field` and `fluid` on every cell, and with
/// `decimate = <decimate>` under the prefixes `field_decimate` and `fluid_decimate`. Every value of
/// the latter must be the average of the cells of its block, and for the velocity of a fluid the
/// average of the mass flux over that of the density.
///
/// Exit status: 0 if the output is as expected, 1 if not, 2 on a usage or I/O error.
///
#include "nix.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
/// dataset of one step with the shape [chunk, nz, ny, nx, components], the components flattened
struct Grid {
  std::array<int, 4>  dims;
  int                 num_components;
  std::vector<double> values;

  double operator()(int ic, int iz, int iy, int ix, int c) const
  {
    return values[(((size_t(ic) * dims[1] + iz) * dims[2] + iy) * dims[3] + ix) * num_components +
                  c];
  }
};

nix::json load_json(const std::string& dirname, int step)
{
  const std::string filename = dirname + "/" + nix::format_step(step) + ".json";
  std::ifstream     ifs(filename);
  if (!ifs) {
    throw std::runtime_error("cannot open " + filename);
  }
  return nix::json::parse(ifs);
}

Grid load_grid(const std::string& dirname, const nix::json& root, const std::string& name)
{
  const auto& entry = root.at("dataset").at(name);
  const auto  shape = entry.at("shape").get<std::vector<int>>();

  Grid grid;
  std::copy_n(shape.begin(), 4, grid.dims.begin());
  grid.num_components = 1;
  for (size_t i = 4; i < shape.size(); i++) {
    grid.num_components *= shape[i];
  }
  grid.values.resize(entry.at("size").get<size_t>() / sizeof(double));

  const std::string fn_data = dirname + "/" + root.at("meta").at("rawfile").get<std::string>();
  std::ifstream     ifs(fn_data, std::ios::binary);
  ifs.seekg(static_cast<std::streamoff>(entry.at("offset").get<size_t>()));
  ifs.read(reinterpret_cast<char*>(grid.values.data()),
           static_cast<std::streamsize>(grid.values.size() * sizeof(double)));
  size_t size = grid.num_components;
  for (int n : grid.dims) {
    size *= n;
  }
  if (!ifs || size != grid.values.size()) {
    throw std::runtime_error("cannot read " + name + " of " + fn_data);
  }
  return grid;
}

/// whether the component of a fluid dataset is a velocity (density, velocity, pressure per fluid)
bool is_velocity(int c)
{
  return c % 5 >= 1 && c % 5 <= 3;
}

bool check(const std::string& name, const Grid& full, const Grid& average, int decimate)
{
  std::array<int, 3> block;
  for (int dir = 0; dir < 3; dir++) {
    const int size = full.dims[dir + 1];
    block[dir]     = std::min(size, decimate);
    if (average.dims[dir + 1] * block[dir] != size) {
      std::cout << "  FAIL  " << name << ": wrong shape" << std::endl;
      return false;
    }
  }
  if (average.dims[0] != full.dims[0] || average.num_components != full.num_components) {
    std::cout << "  FAIL  " << name << ": wrong shape" << std::endl;
    return false;
  }

  const int           nc = full.num_components;
  std::vector<double> max_abs(nc, 0);
  std::vector<double> max_diff(nc, 0);
  for (int ic = 0; ic < average.dims[0]; ic++) {
    for (int jz = 0; jz < average.dims[1]; jz++) {
      for (int jy = 0; jy < average.dims[2]; jy++) {
        for (int jx = 0; jx < average.dims[3]; jx++) {
          for (int c = 0; c < nc; c++) {
            const bool weighted = name == "fluid" && is_velocity(c);
            double     sum      = 0;
            double     weight   = 0;
            double     plain    = 0;
            for (int iz = jz * block[0]; iz < (jz + 1) * block[0]; iz++) {
              for (int iy = jy * block[1]; iy < (jy + 1) * block[1]; iy++) {
                for (int ix = jx * block[2]; ix < (jx + 1) * block[2]; ix++) {
                  const double value = full(ic, iz, iy, ix, c);
                  const double w     = weighted ? full(ic, iz, iy, ix, c - c % 5) : 1.0;
                  sum += w * value;
                  weight += w;
                  plain += value / (block[0] * block[1] * block[2]);
                  max_abs[c] = std::max(max_abs[c], std::abs(value));
                }
              }
            }
            const double expected = weight > 0 ? sum / weight : plain;
            const double diff     = std::abs(average(ic, jz, jy, jx, c) - expected);
            // a NaN must fail as well
            max_diff[c] = diff <= max_diff[c] ? max_diff[c] : diff;
          }
        }
      }
    }
  }

  bool status = !average.values.empty();
  for (int c = 0; c < nc; c++) {
    status = status && max_diff[c] <= 1.0e-13 * max_abs[c];
  }
  std::cout << (status ? "  ok    " : "  FAIL  ") << name << ": " << average.values.size()
            << " averages" << std::endl;
  return status;
}
} // namespace

int main(int argc, char** argv)
{
  if (argc != 4) {
    std::cerr << "usage: hybrid_check_decimate <dir> <step> <decimate>" << std::endl;
    return 2;
  }

  try {
    const int step     = std::stoi(argv[2]);
    const int decimate = std::stoi(argv[3]);
    bool      status   = true;
    for (const std::string diag : {"field", "fluid"}) {
      const std::string dir_full    = std::string(argv[1]) + "/" + diag;
      const std::string dir_average = dir_full + "_decimate";
      const auto        full        = load_json(dir_full, step);
      const auto        average     = load_json(dir_average, step);
      if (average.at("meta").at("decimate").get<int>() != decimate ||
          average.at("dataset").size() != full.at("dataset").size()) {
        std::cout << "  FAIL  " << dir_average << ": wrong decimate or datasets" << std::endl;
        status = false;
        continue;
      }
      for (const auto& [name, entry] : full.at("dataset").items()) {
        status = check(name, load_grid(dir_full, full, name), load_grid(dir_average, average, name),
                       decimate) &&
                 status;
      }
    }
    return status ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 2;
  }
}
