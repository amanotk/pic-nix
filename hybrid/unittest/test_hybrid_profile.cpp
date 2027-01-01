// -*- C++ -*-

#include "hybrid_profile.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <mpi.h>

using hybrid::StageProfile;

namespace
{
/// rounding of the wall clock, which counts the seconds since 1970
constexpr float64 clock_error = 1.0e-5;
} // namespace

TEST_CASE("StageProfile keeps the wait of each stage as a part of its time")
{
  StageProfile profile;
  {
    StageProfile::Scope outer(profile, "outer");
    profile.add_wait(1.0);
    {
      StageProfile::Scope     inner(profile, "inner");
      StageProfile::WaitScope wait(profile);
      const float64           start = nix::wall_clock();
      while (nix::wall_clock() < start + 0.01) {
      }
    }
    profile.add_wait(2.0);
  }
  // outside of all stages, e.g. during the setup
  profile.add_wait(4.0);

  REQUIRE(profile.get_wait().size() == 2);
  REQUIRE(profile.get_wait().at("outer") == 3.0);
  REQUIRE(profile.get_wait().at("inner") > 0.009);
  REQUIRE(profile.get_wait().at("inner") < profile.get_elapsed().at("inner") + clock_error);
  REQUIRE(profile.get_elapsed().at("outer") < 3.0);

  profile.reset();
  REQUIRE(profile.get_wait().empty());
}

TEST_CASE("gather_profile summarizes the busy and the waiting times of the processes")
{
  int rank = 0;
  int size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  StageProfile profile;
  {
    StageProfile::Scope scope(profile, "work");
    profile.add_wait(rank + 1.0);
  }
  if (rank == 0) {
    StageProfile::Scope scope(profile, "root_only");
  } else {
    StageProfile::Scope scope(profile, "others_only");
  }

  const bool full   = GENERATE(false, true);
  const auto result = hybrid::gather_profile(profile, full);
  if (rank != 0) {
    REQUIRE(result.empty());
    return;
  }

  const auto& wait = result["push"]["wait"];
  REQUIRE(wait["size"] == size);
  REQUIRE(wait["min"] == 1.0);
  REQUIRE(wait["max"] == static_cast<float64>(size));
  REQUIRE(wait["mean"] == Catch::Approx(0.5 * (size + 1.0)));
  REQUIRE(wait["min_rank"] == 0);
  REQUIRE(wait["max_rank"] == size - 1);

  // busy + wait is the total time, which is almost zero here
  REQUIRE(result["push"]["busy"]["max"].get<float64>() == Catch::Approx(-1.0).margin(0.1));
  REQUIRE(result["push"]["busy"]["min_rank"] == size - 1);

  // the stages of rank 0
  REQUIRE(result["stage"].size() == 2);
  REQUIRE(result["stage"]["work"]["wait"]["max"] == static_cast<float64>(size));
  REQUIRE(result["stage"]["work"]["elapsed"]["max"].get<float64>() < 0.1);
  REQUIRE(result["stage"]["root_only"]["wait"]["max"] == 0.0);

  REQUIRE(result.contains("rank") == full);
  if (full) {
    REQUIRE(result["rank"]["busy"].size() == size);
    for (int process = 0; process < size; ++process) {
      REQUIRE(result["rank"]["wait"][process] == process + 1.0);
    }
  }
}
