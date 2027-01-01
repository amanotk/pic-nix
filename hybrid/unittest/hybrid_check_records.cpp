// -*- C++ -*-
//
// Check the records of the load balance of a run: the `resource` and `load` diagnostics and the
// `performance` records of the log, all with the values of every process.
//
//   hybrid_check_records <basedir> <number of processes> <number of chunks> <number of records>
//
#include "nix/nix.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using nix::float64;
using nix::json;

namespace
{
void check(bool condition, const std::string& message)
{
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::vector<char> read_file(const std::filesystem::path& path)
{
  std::ifstream stream(path, std::ios::binary);
  check(stream.good(), "cannot open " + path.string());
  return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

/// the msgpack objects of a file, one after the other
std::vector<json> read_records(const std::filesystem::path& path)
{
  std::ifstream stream(path, std::ios::binary);
  check(stream.good(), "cannot open " + path.string());
  std::vector<json> records;
  while (stream.peek() != std::ifstream::traits_type::eof()) {
    records.push_back(json::from_msgpack(stream, false));
  }
  return records;
}

void check_resource(const std::filesystem::path& basedir, size_t nproc, int num_chunks, size_t num)
{
  const auto records = read_records(basedir / "resource.msgpack");
  check(records.size() == num, "wrong number of resource records");
  for (const auto& record : records) {
    const auto chunk = record["rank"]["chunk"]["full"].get<std::vector<int>>();
    const auto load  = record["rank"]["load"]["full"].get<std::vector<float64>>();
    check(chunk.size() == nproc && load.size() == nproc, "wrong number of processes");
    check(std::accumulate(chunk.begin(), chunk.end(), 0) == num_chunks, "wrong number of chunks");
    check(std::abs(std::accumulate(load.begin(), load.end(), 0.0) - 1.0) < 1.0e-12,
          "the load is not normalized");
    check(record["rank"]["memory"]["stats"]["min"].get<float64>() > 0, "no memory");
  }
}

void check_load(const std::filesystem::path& basedir, int nproc, int num_chunks, size_t num)
{
  size_t number = 0;
  for (const auto& entry : std::filesystem::directory_iterator(basedir / "load")) {
    if (entry.path().extension() != ".json") {
      continue;
    }
    ++number;
    const auto root = json::parse(std::ifstream(entry.path()));
    const auto data = read_file(basedir / "load" / root["meta"]["rawfile"].get<std::string>());
    check(root["dataset"]["load"]["shape"] == json({num_chunks, 2}), "wrong shape of the load");
    check(root["dataset"]["rank"]["shape"] == json({num_chunks}), "wrong shape of the ranks");
    // the load of the particles of each chunk, and its rank
    const auto load = root["dataset"]["load"]["offset"].get<size_t>();
    const auto rank = root["dataset"]["rank"]["offset"].get<size_t>();
    for (int i = 0; i < num_chunks; ++i) {
      float64 particle = 0;
      int     process  = -1;
      std::memcpy(&particle, &data.at(load + (2 * i + 1) * sizeof(float64)), sizeof(float64));
      std::memcpy(&process, &data.at(rank + i * sizeof(int)), sizeof(int));
      check(particle > 0, "a chunk without the load of its particles");
      check(process >= 0 && process < nproc, "wrong rank of a chunk");
    }
  }
  check(number == num, "wrong number of load outputs");
}

void check_performance(const std::filesystem::path& basedir, size_t nproc, size_t num)
{
  size_t number = 0;
  for (const auto& array : read_records(basedir / "log.msgpack")) {
    for (const auto& record : array.is_array() ? array : json::array({array})) {
      if (!record.contains("performance")) {
        continue;
      }
      ++number;
      const auto& performance = record["performance"];
      const auto  busy        = performance["rank"]["busy"].get<std::vector<float64>>();
      const auto  wait        = performance["rank"]["wait"].get<std::vector<float64>>();
      check(busy.size() == nproc && wait.size() == nproc, "wrong number of processes");
      for (size_t i = 0; i < nproc; ++i) {
        check(busy[i] > 0 && wait[i] > 0, "a process without computation or without waiting");
      }
      // rank 0 has written its own times as well
      float64 total = 0;
      for (const auto& time : record["push"]["stage"]) {
        total += time.get<float64>();
      }
      check(std::abs(busy[0] + wait[0] - total) < 1.0e-9, "busy + wait is not the time of a push");
      for (const auto& stage : performance["stage"]) {
        // up to the rounding of the wall clock
        check(stage["wait"]["max"].get<float64>() < stage["elapsed"]["max"].get<float64>() + 1.0e-5,
              "a stage waits longer than it takes");
      }
      for (const char* name : {"halo", "particle_migrate", "ohm_reduce"}) {
        check(performance["stage"][name]["wait"]["max"].get<float64>() > 0,
              std::string("no waiting in ") + name);
      }
    }
  }
  check(number == num, "wrong number of performance records");
}
} // namespace

int main(int argc, char** argv)
{
  if (argc != 5) {
    std::cerr << "usage: hybrid_check_records <basedir> <processes> <chunks> <records>\n";
    return 2;
  }
  try {
    const std::filesystem::path basedir = argv[1];
    const int                   nproc   = std::stoi(argv[2]);
    const int                   chunks  = std::stoi(argv[3]);
    const size_t                num     = std::stoul(argv[4]);
    check_resource(basedir, nproc, chunks, num);
    check_load(basedir, nproc, chunks, num);
    check_performance(basedir, nproc, num);
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
  return 0;
}
