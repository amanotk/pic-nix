// -*- C++ -*-
#include "kinetic.hpp"

#include <stdexcept>

namespace hybrid::component
{
void update_kinetic_moments(SchemeServices& services, int num_kinetic_species)
{
  if (num_kinetic_species == 0) {
    return;
  }
  StageProfile::Scope scope(services.profile(), "moment");

  if (services.single_chunk()) {
    // legacy periodic accumulation for a single chunk
    auto& chunk = services.chunks().front();
    chunk.deposit_moment();
    chunk.append_periodic_moment();
    for (int pass = 0; pass < 2; ++pass) {
      chunk.filter_moment();
      services.exchange_halo({HybridChunk::halo_moment()});
    }
    chunk.compute_current();
    return;
  }

  for (auto& chunk : services.chunks()) {
    chunk.deposit_moment();
  }
  services.exchange_halo({HybridChunk::halo_moment_accum()});
  services.exchange_halo({HybridChunk::halo_moment()});

  for (int pass = 0; pass < 2; ++pass) {
    for (auto& chunk : services.chunks()) {
      chunk.filter_moment();
    }
    services.exchange_halo({HybridChunk::halo_moment()});
  }

  for (auto& chunk : services.chunks()) {
    chunk.compute_current();
  }
}

void advance_particles(SchemeServices& services, const PushParameters& param,
                       int num_kinetic_species, bool rollback)
{
  // push with the averaged work field
  {
    StageProfile::Scope scope(services.profile(), "particle_push");
    for (auto& chunk : services.chunks()) {
      chunk.push_particle(param.delt);
    }
  }

  // deposit before sorting so xv remains the accepted particle snapshot
  update_kinetic_moments(services, num_kinetic_species);

  if (rollback) {
    for (auto& chunk : services.chunks()) {
      chunk.rollback_particle();
    }
  } else {
    StageProfile::Scope scope(services.profile(), "particle_migrate");
    services.migrate_particles();
  }
}

void require_kinetic_particles(SchemeServices& services)
{
  int64 local_count = 0;
  for (auto& chunk : services.chunks()) {
    for (const auto& particle : chunk.state().particles) {
      local_count += particle->Np;
    }
  }
  if (services.allreduce_sum(local_count) == 0) {
    throw std::invalid_argument("Hybrid application push requires kinetic particles");
  }
}
} // namespace hybrid::component
