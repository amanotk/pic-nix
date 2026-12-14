// -*- C++ -*-
#ifndef _HYBRID_SCHEME_KINETIC_HPP_
#define _HYBRID_SCHEME_KINETIC_HPP_

#include "services.hpp"

namespace hybrid::component
{
/// deposit, exchange and filter the kinetic moments, and derive the kinetic current; nothing
/// without kinetic species
void update_kinetic_moments(SchemeServices& services, int num_kinetic_species);

/// push the particles with the work field and deposit their moments; then roll the particles
/// back (first PCC2 corrector) or migrate them (second corrector)
void advance_particles(SchemeServices& services, const PushParameters& param,
                       int num_kinetic_species, bool rollback);

/// std::invalid_argument if no rank has a kinetic particle
void require_kinetic_particles(SchemeServices& services);
} // namespace hybrid::component

#endif
