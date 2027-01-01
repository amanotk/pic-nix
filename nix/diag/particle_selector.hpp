// -*- C++ -*-
#ifndef _DIAG_PARTICLE_SELECTOR_HPP_
#define _DIAG_PARTICLE_SELECTOR_HPP_

#include "nix.hpp"
#include "particle.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

NIX_NAMESPACE_BEGIN

/// ID of a particle, stored in the last component of its row (see Particle)
inline int64 get_particle_id(const float64* xu)
{
  int64 id = 0;
  std::memcpy(&id, xu + Particle::Nc - 1, sizeof(id));
  return id;
}

/// whether a particle is marked as a tracker particle, by a negative ID
inline bool is_tracker_particle(const float64* xu)
{
  return get_particle_id(xu) < 0;
}

/// mark a particle as a tracker particle; an ID of zero has no sign and cannot be marked
inline void mark_tracker_particle(float64* xu)
{
  const int64 id = -std::abs(get_particle_id(xu));
  std::memcpy(xu + Particle::Nc - 1, &id, sizeof(id));
}

///
/// @brief Selection of particles by position and by a random fraction
///
/// A particle is selected if it is in the box `xmin` <= x <= `xmax` (the same for y and z; no limit
/// by default) and if the random number of its ID is less than `fraction` (default 0). The random
/// number is a hash of the ID and of `random_seed` (default 0), so that the selection depends
/// neither on the order of the particles nor on the domain decomposition, and that a repeated
/// selection in the same box finds the same particles again.
///
class ParticleSelector
{
private:
  std::array<float64, 3> lower;
  std::array<float64, 3> upper;
  float64                fraction;
  std::uint64_t          seed;

  /// SplitMix64, a bijection with well mixed bits
  static constexpr std::uint64_t mix(std::uint64_t z)
  {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

public:
  explicit ParticleSelector(const json& config)
  {
    constexpr float64 inf = std::numeric_limits<float64>::max();

    lower    = {config.value("xmin", -inf), config.value("ymin", -inf), config.value("zmin", -inf)};
    upper    = {config.value("xmax", +inf), config.value("ymax", +inf), config.value("zmax", +inf)};
    fraction = config.value("fraction", 0.0);
    seed     = static_cast<std::uint64_t>(config.value("random_seed", int64{0}));
  }

  /// uniform random number in [0, 1) of an ID; the mark of a tracker particle does not change it
  static float64 random(int64 id, std::uint64_t seed)
  {
    const auto bits = static_cast<std::uint64_t>(std::abs(id));
    return static_cast<float64>(mix(bits + mix(seed)) >> 11) * 0x1.0p-53;
  }

  /// whether the particle with the row xu is selected
  bool operator()(const float64* xu) const
  {
    for (int dir = 0; dir < 3; dir++) {
      if (!(lower[dir] <= xu[dir] && xu[dir] <= upper[dir])) {
        return false;
      }
    }
    return random(get_particle_id(xu), seed) < fraction;
  }
};

NIX_NAMESPACE_END

#endif
