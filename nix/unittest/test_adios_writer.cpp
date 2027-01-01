// -*- C++ -*-

#include "diag/adios.hpp"

#include <catch2/catch_test_macros.hpp>

#include <adios2.h>
#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
class TestDiag : public nix::Diag
{
public:
  TestDiag() : Diag("adios-test")
  {
  }

  std::shared_ptr<info_type> get_info()
  {
    return info;
  }
};

void write_segment(const std::filesystem::path& basedir, bool is_restart, std::int64_t step,
                   double value)
{
  nix::Diag::initialize(basedir.string(), "adios", "", is_restart);
  if (is_restart) {
    nix::Diag::set_restart_step(static_cast<int>(step));
  }
  {
    TestDiag         diag;
    nix::AdiosWriter writer(diag.get_info());
    const nix::json  config = {
        {"application", {{"adios", {{"AsyncWrite", false}}}}},
    };

    writer.initialize("field", "segments", config);
    writer.define_global_double("field", {1}, {0}, {1});
    writer.open();
    writer.begin_step(step, 0.5 * step);
    writer.put_global_double("field", {0}, {1}, &value, 1);
    writer.end_step();
    writer.close();
  }
  nix::Diag::finalize();
}

template <typename Callable>
std::string thrown_message(Callable&& callable)
{
  try {
    callable();
  } catch (const std::exception& exception) {
    return exception.what();
  }
  return "";
}

std::pair<std::int64_t, double> read_segment(const std::filesystem::path& path)
{
  adios2::ADIOS adios(MPI_COMM_WORLD);
  auto          io     = adios.DeclareIO("segment-reader");
  auto          engine = io.Open(path.string(), adios2::Mode::ReadRandomAccess);
  auto          step   = io.InquireVariable<std::int64_t>("step");
  auto          field  = io.InquireVariable<double>("field");
  field.SetSelection({{0}, {1}});

  std::int64_t        actual_step = -1;
  std::vector<double> actual_value(1);
  engine.Get(step, actual_step, adios2::Mode::Sync);
  engine.Get(field, actual_value, adios2::Mode::Sync);
  engine.Close();
  return {actual_step, actual_value[0]};
}

template <typename T>
T read_scalar_attribute(const std::filesystem::path& path, const std::string& name)
{
  adios2::ADIOS adios(MPI_COMM_WORLD);
  auto          io        = adios.DeclareIO("segment-metadata-reader");
  auto          engine    = io.Open(path.string(), adios2::Mode::ReadRandomAccess);
  auto          attribute = io.InquireAttribute<T>(name);
  REQUIRE(attribute);
  const auto values = attribute.Data();
  REQUIRE(values.size() == 1);
  engine.Close();
  return values[0];
}

std::int64_t read_int64_attribute(const std::filesystem::path& path, const std::string& name)
{
  return read_scalar_attribute<std::int64_t>(path, name);
}

std::int32_t read_run_first_segment(const std::filesystem::path& path)
{
  return read_scalar_attribute<std::int32_t>(path, "run_first_segment");
}

std::int64_t read_restart_step(const std::filesystem::path& path)
{
  return read_int64_attribute(path, "restart_step");
}

std::int64_t read_segment_start_step(const std::filesystem::path& path)
{
  return read_int64_attribute(path, "segment_start_step");
}

// One run of the writer: a fresh run when restart_step < 0, otherwise a restart
// from checkpoint restart_step that writes steps [first, last].
void write_run(const std::filesystem::path& basedir, std::int64_t restart_step, std::int64_t first,
               std::int64_t last, std::int64_t steps_per_segment)
{
  const bool is_restart = restart_step >= 0;
  nix::Diag::initialize(basedir.string(), "adios", "", is_restart);
  if (is_restart) {
    nix::Diag::set_restart_step(static_cast<int>(restart_step));
  }
  {
    TestDiag         diag;
    nix::AdiosWriter writer(diag.get_info());
    const nix::json  config = {
        {"application",
          {{"adios", {{"AsyncWrite", false}, {"steps_per_segment", steps_per_segment}}}}},
    };

    writer.initialize("field", "runs", config);
    writer.define_global_double("field", {1}, {0}, {1});
    writer.open();
    for (std::int64_t step = first; step <= last; step++) {
      writer.begin_step(step, 0.5 * step);
      const double value = 100.0 * (is_restart ? restart_step + 1 : 0) + step;
      writer.put_global_double("field", {0}, {1}, &value, 1);
      writer.end_step();
    }
    writer.close();
  }
  nix::Diag::finalize();
}

// Names, sizes and modification times of everything below path.
std::vector<std::string> directory_listing(const std::filesystem::path& path)
{
  std::vector<std::string> entries;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(path)) {
    std::string item = std::filesystem::relative(entry.path(), path).string();
    if (entry.is_regular_file()) {
      item += fmt::format(" {} {}", entry.file_size(),
                          entry.last_write_time().time_since_epoch().count());
    }
    entries.push_back(item);
  }
  std::sort(entries.begin(), entries.end());
  return entries;
}
} // namespace

TEST_CASE("ADIOS writer round trip")
{
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  REQUIRE(rank == 0);

  const auto basedir = std::filesystem::temp_directory_path() / "picnix-adios-writer-test";
  std::filesystem::remove_all(basedir);
  std::filesystem::create_directories(basedir);
  MPI_Barrier(MPI_COMM_WORLD);

  nix::Diag::initialize(basedir.string(), "adios", "");
  {
    TestDiag         diag;
    nix::AdiosWriter writer(diag.get_info());
    const nix::json  config = {
        {"application", {{"adios", {{"AsyncWrite", false}}}}},
    };

    writer.initialize("field", "roundtrip", config);
    writer.define_global_double("field", {1, 2}, {0, 0}, {1, 2});
    writer.define_global_int32("rank", {1}, {0}, {1});
    writer.define_joined_double("particles", 2, 2);
    writer.define_joined_float("particles_single", 2, 2);
    writer.define_joined_uint64("particles_id", 2);
    REQUIRE_THROWS_AS(writer.define_joined_float("particles", 2, 2), std::invalid_argument);
    REQUIRE_THROWS_AS(writer.define_joined_double("particles_single", 2, 2), std::invalid_argument);
    writer.open();

    for (std::int64_t step = 0; step < 2; step++) {
      writer.begin_step(step, 0.25 * step);
      const float         single[]    = {0.1f + step, 0.2f + step, 0.3f + step, 0.4f + step};
      const double        values[]    = {1.0 + 2.0 * step, 2.0 + 2.0 * step};
      const double        particles[] = {10.0 + step, 11.0 + step, 12.0 + step, 13.0 + step};
      const std::uint64_t ids[]       = {100 + static_cast<std::uint64_t>(step),
                                         200 + static_cast<std::uint64_t>(step)};
      const std::int32_t  rank_value  = 3;
      writer.put_global_double("field", {0, 0}, {1, 2}, values, 2);
      writer.put_global_int32("rank", {0}, {1}, &rank_value, 1);
      writer.put_joined_double("particles", 2, particles);
      writer.put_joined_float("particles_single", 2, single);
      writer.put_joined_uint64("particles_id", 2, ids);
      writer.end_step();
    }
    writer.close();

    adios2::ADIOS adios(MPI_COMM_WORLD);
    auto          io = adios.DeclareIO("reader");
    auto          engine =
        io.Open((basedir / "roundtrip" / "0000.bp").string(), adios2::Mode::ReadRandomAccess);
    auto field        = io.InquireVariable<double>("field");
    auto particles    = io.InquireVariable<double>("particles");
    auto single       = io.InquireVariable<float>("particles_single");
    auto particle_ids = io.InquireVariable<std::uint64_t>("particles_id");
    auto rank         = io.InquireVariable<std::int32_t>("rank");
    auto step         = io.InquireVariable<std::int64_t>("step");
    auto time         = io.InquireVariable<double>("time");

    REQUIRE(field);
    REQUIRE(particles);
    REQUIRE(single);
    REQUIRE(particle_ids);
    REQUIRE(rank);
    REQUIRE(step);
    REQUIRE(time);

    for (std::int64_t expected_step = 0; expected_step < 2; expected_step++) {
      single.SetStepSelection({static_cast<std::size_t>(expected_step), 1});
      single.SetSelection({{0, 0}, {2, 2}});
      std::vector<float> single_values(4);
      engine.Get(single, single_values.data(), adios2::Mode::Sync);
      REQUIRE(single_values == std::vector<float>{0.1f + expected_step, 0.2f + expected_step,
                                                  0.3f + expected_step, 0.4f + expected_step});

      field.SetStepSelection({static_cast<std::size_t>(expected_step), 1});
      particles.SetStepSelection({static_cast<std::size_t>(expected_step), 1});
      particle_ids.SetStepSelection({static_cast<std::size_t>(expected_step), 1});
      rank.SetStepSelection({static_cast<std::size_t>(expected_step), 1});
      step.SetStepSelection({static_cast<std::size_t>(expected_step), 1});
      time.SetStepSelection({static_cast<std::size_t>(expected_step), 1});
      field.SetSelection({{0, 0}, {1, 2}});
      particles.SetSelection({{0, 0}, {2, 2}});
      particle_ids.SetSelection({{0}, {2}});
      rank.SetSelection({{0}, {1}});

      std::vector<double>        values(2);
      std::vector<double>        particle_values(4);
      std::vector<std::uint64_t> ids(2);
      std::vector<std::int32_t>  rank_values(1);
      std::int64_t               actual_step = -1;
      double                     actual_time = -1.0;
      engine.Get(field, values, adios2::Mode::Sync);
      engine.Get(particles, particle_values, adios2::Mode::Sync);
      engine.Get(particle_ids, ids, adios2::Mode::Sync);
      engine.Get(rank, rank_values, adios2::Mode::Sync);
      engine.Get(step, actual_step, adios2::Mode::Sync);
      engine.Get(time, actual_time, adios2::Mode::Sync);
      REQUIRE(actual_step == expected_step);
      REQUIRE(actual_time == 0.25 * expected_step);
      REQUIRE(values[0] == 1.0 + 2.0 * expected_step);
      REQUIRE(values[1] == 2.0 + 2.0 * expected_step);
      REQUIRE(particle_values[0] == 10.0 + expected_step);
      REQUIRE(particle_values[3] == 13.0 + expected_step);
      REQUIRE(ids[0] == 100 + static_cast<std::uint64_t>(expected_step));
      REQUIRE(ids[1] == 200 + static_cast<std::uint64_t>(expected_step));
      REQUIRE(rank_values[0] == 3);
    }

    engine.Close();
  }
  nix::Diag::finalize();
  std::filesystem::remove_all(basedir);
}

TEST_CASE("ADIOS writer completes asynchronous BP5 output on close")
{
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  REQUIRE(rank == 0);

  const auto basedir = std::filesystem::temp_directory_path() / "picnix-adios-async-test";
  std::filesystem::remove_all(basedir);
  std::filesystem::create_directories(basedir);
  MPI_Barrier(MPI_COMM_WORLD);

  nix::Diag::initialize(basedir.string(), "adios", "");
  {
    TestDiag         diag;
    nix::AdiosWriter writer(diag.get_info());
    const nix::json  config = {
        {"application", {{"adios", {{"AsyncWrite", true}}}}},
    };

    writer.initialize("field", "async", config);
    writer.define_global_double("field", {1}, {0}, {1});
    writer.open();
    writer.begin_step(7, 1.5);
    const double value = 42.0;
    writer.put_global_double("field", {0}, {1}, &value, 1);
    writer.end_step();
    writer.close();

    adios2::ADIOS adios(MPI_COMM_WORLD);
    auto          io = adios.DeclareIO("async-reader");
    auto engine = io.Open((basedir / "async" / "0000.bp").string(), adios2::Mode::ReadRandomAccess);
    auto field  = io.InquireVariable<double>("field");
    REQUIRE(field);

    std::vector<double> actual(1);
    field.SetStepSelection({0, 1});
    field.SetSelection({{0}, {1}});
    engine.Get(field, actual, adios2::Mode::Sync);
    REQUIRE(actual[0] == value);
    engine.Close();
  }
  nix::Diag::finalize();
  std::filesystem::remove_all(basedir);
}

TEST_CASE("ADIOS writer rotates at the default segment interval")
{
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  REQUIRE(rank == 0);

  const auto basedir =
      std::filesystem::temp_directory_path() / "picnix-adios-default-rotation-test";
  std::filesystem::remove_all(basedir);
  std::filesystem::create_directories(basedir);
  MPI_Barrier(MPI_COMM_WORLD);

  nix::Diag::initialize(basedir.string(), "adios", "");
  {
    TestDiag         diag;
    nix::AdiosWriter writer(diag.get_info());
    const nix::json  config = {
        {"application", {{"adios", nix::json::object()}}},
    };

    writer.initialize("field", "default-rotation", config);
    writer.define_global_double("field", {1}, {0}, {1});
    writer.open();
    for (std::int64_t step = 0; step <= 100; step++) {
      writer.begin_step(step, 0.5 * step);
      const double value = static_cast<double>(step);
      writer.put_global_double("field", {0}, {1}, &value, 1);
      writer.end_step();
    }
    writer.close();

    REQUIRE(std::filesystem::exists(basedir / "default-rotation" / "0000.bp"));
    REQUIRE(std::filesystem::exists(basedir / "default-rotation" / "0001.bp"));
  }
  nix::Diag::finalize();
  std::filesystem::remove_all(basedir);
}

TEST_CASE("ADIOS writer rotates asynchronous BP5 output")
{
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  REQUIRE(rank == 0);

  const auto basedir = std::filesystem::temp_directory_path() / "picnix-adios-rotation-test";
  std::filesystem::remove_all(basedir);
  std::filesystem::create_directories(basedir);
  MPI_Barrier(MPI_COMM_WORLD);

  nix::Diag::initialize(basedir.string(), "adios", "");
  {
    TestDiag         diag;
    nix::AdiosWriter writer(diag.get_info());
    const nix::json  config = {
        {"application", {{"adios", {{"AsyncWrite", true}, {"steps_per_segment", 2}}}}},
    };

    writer.initialize("field", "rotation", config);
    writer.define_global_double("field", {1}, {0}, {1});
    writer.open();

    for (std::int64_t step = 0; step < 5; step++) {
      writer.begin_step(step, 0.5 * step);
      const double value = 10.0 + step;
      writer.put_global_double("field", {0}, {1}, &value, 1);
      writer.end_step();

      if (step == 1) {
        REQUIRE(std::filesystem::exists(basedir / "rotation" / "0000.bp"));
      }
      if (step == 3) {
        REQUIRE(std::filesystem::exists(basedir / "rotation" / "0001.bp"));
      }
    }

    REQUIRE(std::filesystem::exists(basedir / "rotation" / "0002.bp.tmp"));
    writer.close();

    REQUIRE(read_segment(basedir / "rotation" / "0000.bp") ==
            std::pair<std::int64_t, double>{0, 10.0});
    REQUIRE(read_segment(basedir / "rotation" / "0001.bp") ==
            std::pair<std::int64_t, double>{2, 12.0});
    REQUIRE(read_segment(basedir / "rotation" / "0002.bp") ==
            std::pair<std::int64_t, double>{4, 14.0});
    // restart_step is the checkpoint step of the run, not the segment start.
    REQUIRE(read_restart_step(basedir / "rotation" / "0000.bp") == -1);
    REQUIRE(read_restart_step(basedir / "rotation" / "0001.bp") == -1);
    REQUIRE(read_restart_step(basedir / "rotation" / "0002.bp") == -1);
    REQUIRE(read_segment_start_step(basedir / "rotation" / "0000.bp") == 0);
    REQUIRE(read_segment_start_step(basedir / "rotation" / "0001.bp") == 2);
    REQUIRE(read_segment_start_step(basedir / "rotation" / "0002.bp") == 4);
    REQUIRE_FALSE(std::filesystem::exists(basedir / "rotation" / "0002.bp.tmp"));
  }
  nix::Diag::finalize();
  std::filesystem::remove_all(basedir);
}

TEST_CASE("ADIOS writer segments restart output and replaces fresh output")
{
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  REQUIRE(rank == 0);

  const auto basedir = std::filesystem::temp_directory_path() / "picnix-adios-segment-test";
  std::filesystem::remove_all(basedir);
  std::filesystem::create_directories(basedir);
  MPI_Barrier(MPI_COMM_WORLD);

  const auto base  = basedir / "segments" / "0000.bp";
  const auto part1 = basedir / "segments" / "0001.bp";
  const auto part2 = basedir / "segments" / "0002.bp";
  const auto part3 = basedir / "segments" / "0003.bp";
  const auto temp2 = basedir / "segments" / "0002.bp.tmp";
  write_segment(basedir, false, 0, 10.0);
  write_segment(basedir, true, 1, 20.0);
  std::filesystem::create_directories(temp2);
  write_segment(basedir, true, 2, 30.0);

  REQUIRE(std::filesystem::exists(base));
  REQUIRE(std::filesystem::exists(part1));
  REQUIRE(std::filesystem::exists(part3));
  REQUIRE(std::filesystem::exists(temp2));
  REQUIRE_FALSE(std::filesystem::exists(part2));
  REQUIRE(read_segment(base) == std::pair<std::int64_t, double>{0, 10.0});
  REQUIRE(read_segment(part1) == std::pair<std::int64_t, double>{1, 20.0});
  REQUIRE(read_segment(part3) == std::pair<std::int64_t, double>{2, 30.0});

  write_segment(basedir, false, 3, 40.0);
  REQUIRE(std::filesystem::exists(base));
  REQUIRE_FALSE(std::filesystem::exists(part1));
  REQUIRE_FALSE(std::filesystem::exists(part3));
  REQUIRE_FALSE(std::filesystem::exists(temp2));
  REQUIRE(read_segment(base) == std::pair<std::int64_t, double>{3, 40.0});

  std::filesystem::remove_all(basedir);
}

TEST_CASE("ADIOS writer rejects invalid restart segment state")
{
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  REQUIRE(rank == 0);

  const auto basedir = std::filesystem::temp_directory_path() / "picnix-adios-segment-error-test";
  std::filesystem::remove_all(basedir);
  std::filesystem::create_directories(basedir);
  MPI_Barrier(MPI_COMM_WORLD);

  const nix::json config = {
      {"application", {{"adios", nix::json::object()}}},
  };
  const auto base = basedir / "segments" / "0000.bp";
  const auto temp = basedir / "segments" / "0000.bp.tmp";

  SECTION("engine is fixed to BP5")
  {
    nix::Diag::initialize(basedir.string(), "adios", "");
    {
      TestDiag         diag;
      nix::AdiosWriter writer(diag.get_info());
      const nix::json  config = {
          {"application", {{"adios", {{"engine", "SST"}}}}},
      };
      REQUIRE(thrown_message([&] { writer.initialize("field", "segments", config); }) ==
              "ADIOS2 engine is fixed to BP5; remove application.adios.engine");
    }
    nix::Diag::finalize();
  }

  SECTION("restart step must be initialized")
  {
    write_segment(basedir, false, 0, 10.0);

    nix::Diag::initialize(basedir.string(), "adios", "", true);
    {
      TestDiag         diag;
      nix::AdiosWriter writer(diag.get_info());
      writer.initialize("field", "segments", config);
      writer.define_global_double("field", {1}, {0}, {1});
      REQUIRE(thrown_message([&] { writer.open(); }) == "ADIOS2 restart step was not initialized");
    }
    nix::Diag::finalize();

    REQUIRE(std::filesystem::exists(base));
    REQUIRE_FALSE(std::filesystem::exists(temp));
  }

  SECTION("segments may contain gaps")
  {
    write_segment(basedir, false, 0, 10.0);
    std::filesystem::rename(base, basedir / "segments" / "0002.bp");

    write_segment(basedir, true, 1, 20.0);

    REQUIRE(std::filesystem::exists(basedir / "segments" / "0002.bp"));
    REQUIRE(std::filesystem::exists(basedir / "segments" / "0003.bp"));
    REQUIRE_FALSE(std::filesystem::exists(temp));
    REQUIRE(read_segment(basedir / "segments" / "0003.bp") ==
            std::pair<std::int64_t, double>{1, 20.0});
  }

  std::filesystem::remove_all(basedir);
}

TEST_CASE("ADIOS writer restart leaves temporary segments untouched")
{
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  REQUIRE(rank == 0);

  const auto basedir = std::filesystem::temp_directory_path() / "picnix-adios-orphan-test";
  std::filesystem::remove_all(basedir);
  std::filesystem::create_directories(basedir);
  MPI_Barrier(MPI_COMM_WORLD);

  // A readable dataset left as .bp.tmp (as after a crash) is not promoted,
  // renamed, or deleted by a restart; its index is skipped.
  const auto segments = basedir / "segments";
  write_segment(basedir, false, 0, 10.0);
  write_segment(basedir, true, 1, 20.0);
  std::filesystem::rename(segments / "0001.bp", segments / "0001.bp.tmp");
  const auto orphan_before = directory_listing(segments / "0001.bp.tmp");

  write_segment(basedir, true, 2, 30.0);

  REQUIRE(std::filesystem::exists(segments / "0001.bp.tmp"));
  REQUIRE_FALSE(std::filesystem::exists(segments / "0001.bp"));
  REQUIRE(directory_listing(segments / "0001.bp.tmp") == orphan_before);
  REQUIRE(read_segment(segments / "0002.bp") == std::pair<std::int64_t, double>{2, 30.0});
  REQUIRE(read_segment(segments / "0000.bp") == std::pair<std::int64_t, double>{0, 10.0});

  // An unreadable orphan does not block the restart either.
  std::filesystem::create_directories(segments / "0003.bp.tmp");
  write_segment(basedir, true, 3, 40.0);
  REQUIRE(std::filesystem::exists(segments / "0003.bp.tmp"));
  REQUIRE(read_segment(segments / "0004.bp") == std::pair<std::int64_t, double>{3, 40.0});
  std::filesystem::remove_all(basedir);
}

TEST_CASE("ADIOS writer keeps run attributes across rotations and repeated restarts")
{
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  REQUIRE(rank == 0);

  const auto basedir = std::filesystem::temp_directory_path() / "picnix-adios-restart-step-test";
  std::filesystem::remove_all(basedir);
  std::filesystem::create_directories(basedir);
  MPI_Barrier(MPI_COMM_WORLD);

  // Fresh run writes steps 0-2, restart from 1 writes 1-3, restart from 3
  // writes 3-4; two output steps per segment.
  write_run(basedir, -1, 0, 2, 2);
  write_run(basedir, 1, 1, 3, 2);
  write_run(basedir, 3, 3, 4, 2);

  struct Expected {
    std::int64_t restart_step;
    std::int64_t segment_start_step;
    std::int32_t run_first_segment;
  };
  const std::vector<Expected> expected = {{-1, 0, 0}, {-1, 2, 0}, {1, 1, 2}, {1, 3, 2}, {3, 3, 4}};
  const auto                  runs     = basedir / "runs";
  for (std::size_t index = 0; index < expected.size(); index++) {
    const auto path = runs / fmt::format("{:04d}.bp", index);
    INFO("segment " << path.filename().string());
    REQUIRE(std::filesystem::exists(path));
    REQUIRE(read_restart_step(path) == expected[index].restart_step);
    REQUIRE(read_segment_start_step(path) == expected[index].segment_start_step);
    REQUIRE(read_run_first_segment(path) == expected[index].run_first_segment);
    REQUIRE(read_segment(path).first == expected[index].segment_start_step);
  }
  REQUIRE_FALSE(std::filesystem::exists(runs / "0005.bp"));
  std::filesystem::remove_all(basedir);
}

TEST_CASE("ADIOS fresh run cleanup is eager")
{
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  REQUIRE(rank == 0);

  const auto basedir = std::filesystem::temp_directory_path() / "picnix-adios-eager-cleanup-test";
  std::filesystem::remove_all(basedir);
  std::filesystem::create_directories(basedir);
  MPI_Barrier(MPI_COMM_WORLD);

  const auto base  = basedir / "segments" / "0000.bp";
  const auto part1 = basedir / "segments" / "0001.bp";
  const auto temp2 = basedir / "segments" / "0002.bp.tmp";
  write_segment(basedir, false, 0, 10.0);
  write_segment(basedir, true, 1, 20.0);
  std::filesystem::create_directories(temp2);

  REQUIRE(std::filesystem::exists(base));
  REQUIRE(std::filesystem::exists(part1));
  REQUIRE(std::filesystem::exists(temp2));

  nix::AdiosWriter::prepare_fresh_run(basedir.string(), "segments");

  REQUIRE_FALSE(std::filesystem::exists(base));
  REQUIRE_FALSE(std::filesystem::exists(part1));
  REQUIRE_FALSE(std::filesystem::exists(temp2));
  std::filesystem::remove_all(basedir);
}
