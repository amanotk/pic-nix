// -*- C++ -*-
#ifndef _HYBRID_SCHEME_OHM_HPP_
#define _HYBRID_SCHEME_OHM_HPP_

#include "services.hpp"

#include <ostream>

namespace hybrid::component
{
/// solve Ohm's law for the electric field of the work state (SSOR2), then filter it
/// filter_passes times; the SSOR2 history goes to log
void solve_ohm(SchemeServices& services, const PushParameters& param, int step, int stage_index,
               int filter_passes, std::ostream& log);
} // namespace hybrid::component

#endif
