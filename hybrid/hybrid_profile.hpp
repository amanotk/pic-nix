// -*- C++ -*-
#ifndef _HYBRID_PROFILE_HPP_
#define _HYBRID_PROFILE_HPP_

#include "hybrid.hpp"

#include "nix/nix.hpp"
#include "nix/performance.hpp"

#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace hybrid
{
///
/// Wall-clock time of the stages of a push. Stages nest; the time of a stage excludes the time
/// of the stages nested in it, so that the stage times add up to the total. The part of each stage
/// spent in blocking MPI calls, i.e. mostly waiting for other processes, is also kept.
///
class StageProfile
{
public:
  class Scope
  {
  public:
    Scope(StageProfile& profile, const char* name) : profile(profile)
    {
      profile.begin(name);
    }
    ~Scope()
    {
      profile.end();
    }
    Scope(const Scope&)            = delete;
    Scope& operator=(const Scope&) = delete;

  private:
    StageProfile& profile;
  };

  /// a blocking MPI call within the current stage; no stage may begin or end in it
  class WaitScope
  {
  public:
    WaitScope(StageProfile& profile) : profile(profile), start(nix::wall_clock())
    {
    }
    ~WaitScope()
    {
      profile.add_wait(nix::wall_clock() - start);
    }
    WaitScope(const WaitScope&)            = delete;
    WaitScope& operator=(const WaitScope&) = delete;

  private:
    StageProfile& profile;
    float64       start;
  };

  void reset()
  {
    elapsed.clear();
    wait.clear();
    stack.clear();
  }

  void begin(const char* name)
  {
    const float64 now = nix::wall_clock();
    if (!stack.empty()) {
      elapsed[stack.back().first] += now - stack.back().second;
    }
    stack.emplace_back(name, now);
  }

  void end()
  {
    const float64 now = nix::wall_clock();
    elapsed[stack.back().first] += now - stack.back().second;
    stack.pop_back();
    if (!stack.empty()) {
      stack.back().second = now;
    }
  }

  const std::map<std::string, float64>& get_elapsed() const
  {
    return elapsed;
  }

  /// time of the stages in blocking MPI calls; stages without such calls are missing
  const std::map<std::string, float64>& get_wait() const
  {
    return wait;
  }

  /// add to the waiting time of the current stage, if any
  void add_wait(float64 time)
  {
    if (!stack.empty()) {
      wait[stack.back().first] += time;
    }
  }

private:
  std::map<std::string, float64>               elapsed;
  std::map<std::string, float64>               wait;
  std::vector<std::pair<std::string, float64>> stack;
};

///
/// Statistics of the stage times over the processes (collective). "busy" is the time outside of
/// blocking MPI calls. With `full`, "rank" lists the busy and the waiting time of every process.
/// The stages are those of rank 0. Returns an empty object on the other ranks.
///
inline nix::json gather_profile(const StageProfile& profile, bool full,
                                MPI_Comm comm = MPI_COMM_WORLD)
{
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  // every process sends the times of the same stages
  std::string names;
  for (const auto& [name, time] : profile.get_elapsed()) {
    names += name + "\n";
  }
  int length = static_cast<int>(names.size());
  MPI_Bcast(&length, 1, MPI_INT, 0, comm);
  names.resize(length);
  MPI_Bcast(names.data(), length, MPI_CHAR, 0, comm);
  std::vector<std::string> stages;
  std::istringstream       stream(names);
  for (std::string name; std::getline(stream, name);) {
    stages.push_back(name);
  }

  // busy, wait, and then the elapsed and the waiting time of each stage
  const auto find = [](const std::map<std::string, float64>& times, const std::string& name) {
    const auto it = times.find(name);
    return it == times.end() ? 0.0 : it->second;
  };
  std::vector<float64> local(2, 0.0);
  for (const auto& [name, time] : profile.get_elapsed()) {
    local[0] += time;
  }
  for (const auto& [name, time] : profile.get_wait()) {
    local[0] -= time;
    local[1] += time;
  }
  for (const auto& name : stages) {
    local.push_back(find(profile.get_elapsed(), name));
    local.push_back(find(profile.get_wait(), name));
  }

  const int            count = static_cast<int>(local.size());
  std::vector<float64> all(rank == 0 ? static_cast<size_t>(size) * count : 0);
  MPI_Gather(local.data(), count, MPI_DOUBLE, all.data(), count, MPI_DOUBLE, 0, comm);
  if (rank != 0) {
    return nix::json::object();
  }

  const auto column = [&](int index) {
    std::vector<float64> values(size);
    for (int process = 0; process < size; ++process) {
      values[process] = all[static_cast<size_t>(process) * count + index];
    }
    return values;
  };

  nix::json result = {
      {"schema_version", "hybrid-1"},
      {"push",
       {{"busy", nix::summarize_ranks(column(0))}, {"wait", nix::summarize_ranks(column(1))}}},
      {"stage", nix::json::object()},
  };
  for (size_t i = 0; i < stages.size(); ++i) {
    const int index            = 2 + 2 * static_cast<int>(i);
    result["stage"][stages[i]] = {{"elapsed", nix::summarize_ranks(column(index))},
                                  {"wait", nix::summarize_ranks(column(index + 1))}};
  }
  if (full) {
    result["rank"] = {{"busy", column(0)}, {"wait", column(1)}};
  }
  return result;
}
} // namespace hybrid

#endif
