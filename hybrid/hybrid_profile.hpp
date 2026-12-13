// -*- C++ -*-
#ifndef _HYBRID_PROFILE_HPP_
#define _HYBRID_PROFILE_HPP_

#include "nix/nix.hpp"

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace hybrid
{
///
/// Wall-clock time of the stages of a push. Stages nest; the time of a stage excludes the time
/// of the stages nested in it, so that the stage times add up to the total.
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

  void reset()
  {
    elapsed.clear();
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

private:
  std::map<std::string, float64>               elapsed;
  std::vector<std::pair<std::string, float64>> stack;
};
} // namespace hybrid

#endif
