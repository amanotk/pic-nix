// -*- C++ -*-
#ifndef _NIX_PERFORMANCE_HPP_
#define _NIX_PERFORMANCE_HPP_

#include "nix.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

NIX_NAMESPACE_BEGIN

///
/// @brief steps at which the performance is sampled, given by [application.performance]
///
class PerformanceSchedule
{
public:
  ///
  /// @brief read the schedule
  /// @param application application section of the configuration
  /// @return false if the configuration is invalid
  /// @note there are no samples without a performance section
  ///
  bool configure(const json& application)
  {
    enabled = false;

    if (application.contains("performance") == false) {
      return true;
    }

    const auto& config = application["performance"];
    if (config.is_object() == false) {
      return false;
    }

    if ((config.contains("enabled") && config["enabled"].is_boolean() == false) ||
        (config.contains("interval") && config["interval"].is_number_integer() == false) ||
        (config.contains("offset") && config["offset"].is_number_integer() == false)) {
      return false;
    }

    enabled  = config.value("enabled", true);
    interval = config.value("interval", 100);
    offset   = config.value("offset", 0);

    if (interval <= 0 || offset < 0 || offset >= interval) {
      return false;
    }

    return true;
  }

  /// @brief return true if the step is sampled
  bool is_sample(int step) const
  {
    return enabled && step >= offset && (step - offset) % interval == 0;
  }

private:
  bool enabled  = false;
  int  interval = 100;
  int  offset   = 0;
};

///
/// @brief statistics of a value over the ranks
/// @param values value of each rank
///
inline json summarize_ranks(const std::vector<float64>& values)
{
  std::vector<float64> sorted = values;
  std::sort(sorted.begin(), sorted.end());

  const auto percentile = [&](float64 q) {
    float64 position = q * static_cast<float64>(sorted.size() - 1);
    size_t  lower    = static_cast<size_t>(std::floor(position));
    size_t  upper    = static_cast<size_t>(std::ceil(position));
    float64 weight   = position - static_cast<float64>(lower);
    return sorted[lower] * (1.0 - weight) + sorted[upper] * weight;
  };

  auto min_it = std::min_element(values.begin(), values.end());
  auto max_it = std::max_element(values.begin(), values.end());

  return {
      {"size", values.size()},
      {"min", *min_it},
      {"max", *max_it},
      {"mean", std::accumulate(values.begin(), values.end(), 0.0) / values.size()},
      {"median", percentile(0.5)},
      {"p95", percentile(0.95)},
      {"min_rank", std::distance(values.begin(), min_it)},
      {"max_rank", std::distance(values.begin(), max_it)},
  };
}

NIX_NAMESPACE_END

#endif
