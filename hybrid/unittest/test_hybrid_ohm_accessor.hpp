// -*- C++ -*-
#ifndef _TEST_HYBRID_OHM_ACCESSOR_HPP_
#define _TEST_HYBRID_OHM_ACCESSOR_HPP_

#include "ohm/hybrid_ohm.hpp"

#include <functional>
#include <utility>
#include <vector>

namespace hybrid_test
{
///
/// HybridOhm::Accessor over given systems, with the halo exchange and the reduction as
/// callbacks (by default: no exchange, local sums)
///
class OhmTestAccessor : public hybrid::HybridOhm::Accessor
{
public:
  std::vector<hybrid::engine::OhmSystemView>                   systems;
  std::function<void()>                                        exchange = []() {};
  std::function<std::pair<float64, float64>(float64, float64)> reduce =
      [](float64 first, float64 second) { return std::pair{first, second}; };

  hybrid::engine::OhmSystemView get_system(int index) const override
  {
    return systems[index];
  }

  void exchange_electric() override
  {
    exchange();
  }

  std::pair<float64, float64> allreduce_sum(float64 first, float64 second) override
  {
    return reduce(first, second);
  }

  int get_num_chunks() const override
  {
    return static_cast<int>(systems.size());
  }
};
} // namespace hybrid_test

#endif
