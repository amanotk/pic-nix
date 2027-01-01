// -*- C++ -*-
#ifndef _HYBRID_SCHEME_FIELD_FLUID_HPP_
#define _HYBRID_SCHEME_FIELD_FLUID_HPP_

#include "services.hpp"

#include "engine/rk3.hpp"

namespace hybrid::component
{
/// advance the magnetic field (constrained transport) and the fluid (MC2) from the accepted to
/// the work state (a PCC2 stage)
void advance_field_fluid(SchemeServices& services, const PushParameters& param);

/// one RK3 stage of the magnetic field and the fluid in the work state
void advance_field_fluid_rk3(SchemeServices& services, const PushParameters& param,
                             const engine::Rk3Coefficients& coefficients);

/// average the work state with the accepted state
void average_work_state(SchemeServices& services);

/// copy the accepted state (fluid and fields) to the work state at the start of a step
void copy_state_to_work(SchemeServices& services);

/// make the work state the accepted one at the end of a step; the arrays are exchanged, so that the
/// work state is undefined until the next copy_state_to_work()
void commit_work_to_state(SchemeServices& services);
} // namespace hybrid::component

#endif
