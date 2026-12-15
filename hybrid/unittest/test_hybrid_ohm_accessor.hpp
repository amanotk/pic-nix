// -*- C++ -*-
#ifndef _TEST_HYBRID_OHM_ACCESSOR_HPP_
#define _TEST_HYBRID_OHM_ACCESSOR_HPP_

#include "ohm/hybrid_ohm.hpp"

#include <functional>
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
  std::vector<hybrid::engine::OhmSystemView> systems;
  std::function<void()>                      exchange = []() {};
  std::function<void(float64*, int)>         reduce   = [](float64*, int) {};

  hybrid::engine::OhmSystemView get_system(int index) const override
  {
    return systems[index];
  }

  void exchange_electric() override
  {
    exchange();
  }

  void allreduce_sum(float64* values, int count) override
  {
    reduce(values, count);
  }

  int get_num_chunks() const override
  {
    return static_cast<int>(systems.size());
  }
};
} // namespace hybrid_test

#endif
