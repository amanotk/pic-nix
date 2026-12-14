// -*- C++ -*-
#ifndef _HYBRID_SCHEME_PHASE_SPEED_HPP_
#define _HYBRID_SCHEME_PHASE_SPEED_HPP_

#include "services.hpp"

namespace hybrid::component
{
/// maximum phase speeds at cell centers and faces from the accepted state
void compute_phase_speed(SchemeServices& services, const PushParameters& param);

/// abort if the time step exceeds the CFL limit of the phase speeds
void check_courant_number(SchemeServices& services, const PushParameters& param, int step);
} // namespace hybrid::component

#endif
