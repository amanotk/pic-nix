// -*- C++ -*-
#ifndef _HYBRID_SCHEME_OHM_HPP_
#define _HYBRID_SCHEME_OHM_HPP_

#include "services.hpp"

#include <ostream>

namespace hybrid::component
{
/// solve Ohm's law for the electric field of the work state with services.ohm_solver(), then
/// filter it filter_passes times; the residual history of the solver goes to log
void solve_ohm(SchemeServices& services, const PushParameters& param, int step, int stage_index,
               int filter_passes, std::ostream& log);
} // namespace hybrid::component

#endif
