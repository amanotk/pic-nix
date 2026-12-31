// -*- C++ -*-
#ifndef _HYBRID_SCHEME_KINETIC_HPP_
#define _HYBRID_SCHEME_KINETIC_HPP_

#include "services.hpp"

namespace hybrid::component
{
/// deposit, exchange and filter the kinetic moments, and derive the kinetic current; nothing
/// without kinetic species. The moments are filtered filter_passes times.
void update_kinetic_moments(SchemeServices& services, int num_kinetic_species, int filter_passes);

/// push the particles with the work field and deposit their moments; then roll the particles
/// back (first PCC2 corrector) or migrate them (second corrector)
void advance_particles(SchemeServices& services, const PushParameters& param,
                       int num_kinetic_species, int filter_passes, bool rollback);

/// push the particles with push_field (needs its halo), deposit their moments and migrate them
void advance_particles_once(SchemeServices& services, const PushParameters& param,
                            int num_kinetic_species, int filter_passes);

/// sort the particles by cell, as after a migration, if the setup of the run has not done so
void sort_particles(SchemeServices& services);

/// std::invalid_argument if no rank has a kinetic particle
void require_kinetic_particles(SchemeServices& services);
} // namespace hybrid::component

#endif
