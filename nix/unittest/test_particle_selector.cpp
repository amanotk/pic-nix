// -*- C++ -*-

#include "diag/particle_selector.hpp"
#include "nix.hpp"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <cstring>

using namespace nix;

namespace
{
std::array<float64, Particle::Nc> make_particle(float64 x, float64 y, float64 z, int64 id)
{
  std::array<float64, Particle::Nc> xu = {x, y, z, 0, 0, 0, 0};
  std::memcpy(&xu[6], &id, sizeof(id));
  return xu;
}

int count_selected(const ParticleSelector& selector, int num_particles)
{
  int count = 0;
  for (int64 id = 0; id < num_particles; id++) {
    count += selector(make_particle(0, 0, 0, id).data()) ? 1 : 0;
  }
  return count;
}
} // namespace

TEST_CASE("mark of a tracker particle is a negative ID")
{
  auto xu = make_particle(1, 2, 3, 42);
  REQUIRE_FALSE(is_tracker_particle(xu.data()));

  mark_tracker_particle(xu.data());
  REQUIRE(is_tracker_particle(xu.data()));
  REQUIRE(get_particle_id(xu.data()) == -42);

  // marking again changes nothing
  mark_tracker_particle(xu.data());
  REQUIRE(get_particle_id(xu.data()) == -42);

  // zero has no sign
  xu = make_particle(1, 2, 3, 0);
  mark_tracker_particle(xu.data());
  REQUIRE_FALSE(is_tracker_particle(xu.data()));
}

TEST_CASE("ParticleSelector selects an inclusive box")
{
  const ParticleSelector selector(
      json{{"xmin", -1.0}, {"xmax", 2.0}, {"zmin", 5}, {"fraction", 1}});

  REQUIRE(selector(make_particle(-1, 0, 5, 1).data()));
  REQUIRE(selector(make_particle(2, 1.0e+10, 1.0e+10, 2).data()));
  REQUIRE_FALSE(selector(make_particle(-1.001, 0, 5, 1).data()));
  REQUIRE_FALSE(selector(make_particle(2.001, 0, 5, 1).data()));
  REQUIRE_FALSE(selector(make_particle(0, 0, 4.999, 1).data()));
}

TEST_CASE("ParticleSelector selects a random fraction")
{
  const int N = 100000;

  // nothing by default
  REQUIRE(count_selected(ParticleSelector(json::object()), N) == 0);
  REQUIRE(count_selected(ParticleSelector(json{{"fraction", 0.0}}), N) == 0);
  REQUIRE(count_selected(ParticleSelector(json{{"fraction", 1.0}}), N) == N);

  // consecutive IDs give independent random numbers: within five standard deviations
  for (float64 fraction : {0.001, 0.01, 0.3, 0.9}) {
    for (int seed : {0, 1, 12345}) {
      const ParticleSelector selector(json{{"fraction", fraction}, {"random_seed", seed}});
      const float64          sigma = std::sqrt(N * fraction * (1 - fraction));
      REQUIRE(std::abs(count_selected(selector, N) - N * fraction) < 5 * sigma);
    }
  }
}

TEST_CASE("ParticleSelector depends only on the ID and the seed")
{
  const int              N = 10000;
  const ParticleSelector selector(json{{"fraction", 0.5}, {"random_seed", 1}});
  const ParticleSelector other(json{{"fraction", 0.5}, {"random_seed", 2}});
  const ParticleSelector smaller(json{{"fraction", 0.1}, {"random_seed", 1}});

  int num_both = 0;
  for (int64 id = 1; id <= N; id++) {
    auto       xu       = make_particle(0, 0, 0, id);
    const bool selected = selector(xu.data());
    num_both += selected && other(xu.data()) ? 1 : 0;

    // a smaller fraction selects a part of the same particles
    REQUIRE((!smaller(xu.data()) || selected));

    // the same for a particle that is already marked
    mark_tracker_particle(xu.data());
    REQUIRE(selector(xu.data()) == selected);
  }

  // the selections of two seeds are independent
  REQUIRE(std::abs(num_both - 0.25 * N) < 5 * std::sqrt(0.25 * 0.75 * N));
}
