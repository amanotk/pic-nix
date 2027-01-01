// -*- C++ -*-

#include "adios.hpp"

#include <adios2.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

namespace
{
std::string parameter_value(const nix::json& value)
{
  if (value.is_string()) {
    return value.get<std::string>();
  }
  if (value.is_boolean()) {
    return value.get<bool>() ? "true" : "false";
  }
  if (value.is_number()) {
    return value.dump();
  }

  throw std::invalid_argument("ADIOS2 parameters must be scalar values");
}

std::filesystem::path segment_path(const std::filesystem::path& base, int index)
{
  return base / fmt::format("{:04d}.bp", index);
}

std::filesystem::path temporary_path(const std::filesystem::path& path)
{
  return path.string() + ".tmp";
}

std::optional<int> segment_index(const std::filesystem::path& base,
                                 const std::filesystem::path& candidate)
{
  if (candidate.extension() != ".bp") {
    return std::nullopt;
  }
  const std::string digits = candidate.stem().string();

  if (std::all_of(digits.begin(), digits.end(),
                  [](unsigned char ch) { return std::isdigit(ch); }) == false) {
    return std::nullopt;
  }

  int index = 0;
  for (const char digit : digits) {
    const int value = digit - '0';
    if (index > (std::numeric_limits<int>::max() - value) / 10) {
      return std::nullopt;
    }
    index = index * 10 + value;
  }
  if (candidate.filename() != segment_path(base, index).filename()) {
    return std::nullopt;
  }
  return index;
}

std::optional<int> dataset_index(const std::filesystem::path& base,
                                 const std::filesystem::path& candidate)
{
  return segment_index(base, candidate);
}

std::optional<int> temporary_dataset_index(const std::filesystem::path& base,
                                           const std::filesystem::path& candidate)
{
  const std::string suffix = ".tmp";
  const std::string name   = candidate.string();
  if (name.size() <= suffix.size() ||
      name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
    return std::nullopt;
  }
  return dataset_index(base, name.substr(0, name.size() - suffix.size()));
}

// Restart never modifies existing segments: an interrupted `.bp.tmp` may hold
// recoverable data, so its index is treated as used and left for offline tools.
int next_segment_index(const std::filesystem::path& base)
{
  int max_index = -1;
  if (std::filesystem::exists(base)) {
    for (const auto& entry : std::filesystem::directory_iterator(base)) {
      auto index = dataset_index(base, entry.path());
      if (index.has_value() == false) {
        index = temporary_dataset_index(base, entry.path());
      }
      if (index.has_value()) {
        max_index = std::max(max_index, *index);
      }
    }
  }
  if (max_index < 0) {
    return 0;
  }
  if (max_index == std::numeric_limits<int>::max()) {
    throw std::overflow_error("ADIOS2 diagnostic segment index overflow");
  }
  return max_index + 1;
}

void remove_segments(const std::filesystem::path& base)
{
  std::filesystem::remove_all(base);
}

void broadcast_rank0_error(std::string& error)
{
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  int size = 0;
  if (rank == 0) {
    if (error.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      error = "rank 0 filesystem error message is too long";
    }
    size = static_cast<int>(error.size());
  }
  MPI_Bcast(&size, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (rank != 0) {
    error.resize(size);
  }
  if (size > 0) {
    MPI_Bcast(error.data(), size, MPI_CHAR, 0, MPI_COMM_WORLD);
    throw std::runtime_error(error);
  }
}
} // namespace

namespace nix
{
struct AdiosWriter::Impl {
  using Dims = AdiosWriter::Dims;

  std::shared_ptr<Diag::info_type> info;
  std::unique_ptr<adios2::ADIOS>   adios;
  std::unique_ptr<adios2::IO>      io;
  std::unique_ptr<adios2::Engine>  engine;
  std::filesystem::path            base_path;
  std::filesystem::path            filename;
  std::filesystem::path            temporary_filename;

  std::optional<adios2::Variable<std::int64_t>>          step_variable;
  std::optional<adios2::Variable<double>>                time_variable;
  std::map<std::string, adios2::Variable<double>>        double_variables;
  std::map<std::string, adios2::Variable<float>>         float_variables;
  std::map<std::string, adios2::Variable<std::int32_t>>  int32_variables;
  std::map<std::string, adios2::Variable<std::uint64_t>> uint64_variables;

  std::int64_t steps_per_segment  = 100;
  std::int64_t segment_step_count = 0;
  int          next_segment       = 0;
  int          run_first_segment  = 0;
  bool         writer_open        = false;
  bool         step_open          = false;

  explicit Impl(std::shared_ptr<Diag::info_type> info) : info(std::move(info))
  {
  }

  bool has_variable(const std::string& name) const
  {
    return double_variables.count(name) != 0 || float_variables.count(name) != 0 ||
           int32_variables.count(name) != 0 || uint64_variables.count(name) != 0;
  }
};

bool AdiosWriter::available()
{
  return true;
}

void AdiosWriter::prepare_fresh_run(const std::string& basedir, const std::string& prefix)
{
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  std::string error;
  if (rank == 0) {
    try {
      const std::filesystem::path base = std::filesystem::path(basedir) / prefix;
      std::filesystem::create_directories(base);
      remove_segments(base);
    } catch (const std::exception& exception) {
      error = exception.what();
    }
  }
  broadcast_rank0_error(error);
}

AdiosWriter::AdiosWriter(std::shared_ptr<Diag::info_type> info)
    : impl(std::make_unique<Impl>(std::move(info)))
{
}

AdiosWriter::~AdiosWriter()
{
  if (impl != nullptr && impl->engine != nullptr) {
    try {
      close();
    } catch (...) {
    }
  }
}

void AdiosWriter::initialize(const std::string& diagnostic, const std::string& prefix,
                             const json& config)
{
  if (impl->adios != nullptr) {
    throw std::logic_error("ADIOS2 writer initialized more than once");
  }

  const json application  = config.value("application", json::object());
  const json adios_config = application.value("adios", json::object());
  if (adios_config.is_object() == false) {
    throw std::invalid_argument("application.adios must be a table");
  }

  if (adios_config.contains("engine")) {
    throw std::invalid_argument("ADIOS2 engine is fixed to BP5; remove application.adios.engine");
  }
  impl->adios = std::make_unique<adios2::ADIOS>(MPI_COMM_WORLD);
  impl->io    = std::make_unique<adios2::IO>(impl->adios->DeclareIO("PICNIX"));
  impl->io->SetEngine("BP5");
  impl->base_path = std::filesystem::path(impl->info->basedir) / prefix;
  impl->filename  = impl->base_path;

  adios2::Params adios_parameters{{"AsyncWrite", "true"}};
  for (auto it = adios_config.begin(); it != adios_config.end(); ++it) {
    if (it.key() == "steps_per_segment") {
      if (it.value().is_number_integer() == false || it.value().get<std::int64_t>() < 0) {
        throw std::invalid_argument(
            "application.adios.steps_per_segment must be a non-negative integer");
      }
      impl->steps_per_segment = it.value().get<std::int64_t>();
      continue;
    }
    adios_parameters[it.key()] = parameter_value(it.value());
  }
  impl->io->SetParameters(adios_parameters);

  impl->io->DefineAttribute<std::string>("picnix_schema", "diagnostic-bp-v1");
  impl->io->DefineAttribute<std::string>("diagnostic", diagnostic);
  impl->io->DefineAttribute<std::string>("prefix", prefix);

  impl->step_variable = impl->io->DefineVariable<std::int64_t>("step");
  impl->time_variable = impl->io->DefineVariable<double>("time");
}

void AdiosWriter::define_global_double(const std::string& name, const Dims& shape,
                                       const Dims& start, const Dims& count)
{
  if (impl->io == nullptr || impl->engine != nullptr) {
    throw std::logic_error("ADIOS2 variables must be defined before opening the engine");
  }
  if (impl->has_variable(name)) {
    throw std::invalid_argument("duplicate ADIOS2 variable: " + name);
  }

  impl->double_variables.emplace(
      name, impl->io->DefineVariable<double>(name, shape, start, count, false));
}

void AdiosWriter::define_global_int32(const std::string& name, const Dims& shape, const Dims& start,
                                      const Dims& count)
{
  if (impl->io == nullptr || impl->engine != nullptr) {
    throw std::logic_error("ADIOS2 variables must be defined before opening the engine");
  }
  if (impl->has_variable(name)) {
    throw std::invalid_argument("duplicate ADIOS2 variable: " + name);
  }

  impl->int32_variables.emplace(
      name, impl->io->DefineVariable<std::int32_t>(name, shape, start, count, false));
}

void AdiosWriter::define_joined_double(const std::string& name, std::size_t width,
                                       std::size_t count)
{
  if (impl->io == nullptr || impl->engine != nullptr) {
    throw std::logic_error("ADIOS2 variables must be defined before opening the engine");
  }
  if (impl->has_variable(name)) {
    throw std::invalid_argument("duplicate ADIOS2 variable: " + name);
  }

  impl->double_variables.emplace(name,
                                 impl->io->DefineVariable<double>(name, {adios2::JoinedDim, width},
                                                                  {}, {count, width}, false));
}

void AdiosWriter::define_joined_float(const std::string& name, std::size_t width, std::size_t count)
{
  if (impl->io == nullptr || impl->engine != nullptr) {
    throw std::logic_error("ADIOS2 variables must be defined before opening the engine");
  }
  if (impl->has_variable(name)) {
    throw std::invalid_argument("duplicate ADIOS2 variable: " + name);
  }

  impl->float_variables.emplace(
      name,
      impl->io->DefineVariable<float>(name, {adios2::JoinedDim, width}, {}, {count, width}, false));
}

void AdiosWriter::define_joined_uint64(const std::string& name, std::size_t count)
{
  if (impl->io == nullptr || impl->engine != nullptr) {
    throw std::logic_error("ADIOS2 variables must be defined before opening the engine");
  }
  if (impl->has_variable(name)) {
    throw std::invalid_argument("duplicate ADIOS2 variable: " + name);
  }

  impl->uint64_variables.emplace(
      name, impl->io->DefineVariable<std::uint64_t>(name, {adios2::JoinedDim}, {}, {count}, false));
}

void AdiosWriter::open()
{
  if (impl->io == nullptr || impl->engine != nullptr || impl->writer_open) {
    throw std::logic_error("invalid ADIOS2 engine open state");
  }

  const std::filesystem::path base    = impl->base_path;
  int                         segment = 0;
  std::string                 error;
  if (impl->info->world_rank == 0) {
    try {
      if (impl->info->is_restart) {
        if (impl->info->restart_step < 0) {
          throw std::logic_error("ADIOS2 restart step was not initialized");
        }
        segment = next_segment_index(base);
      } else {
        remove_segments(base);
      }
      std::filesystem::create_directories(base);
    } catch (const std::exception& exception) {
      error = exception.what();
    }
  }
  broadcast_rank0_error(error);
  MPI_Bcast(&segment, 1, MPI_INT, 0, MPI_COMM_WORLD);

  // Segments open lazily at their first step so that segment_start_step is known.
  impl->next_segment      = segment;
  impl->run_first_segment = segment;
  impl->writer_open       = true;
}

void AdiosWriter::open_segment(int segment, std::int64_t segment_start_step)
{
  if (impl->io == nullptr || impl->engine != nullptr) {
    throw std::logic_error("invalid ADIOS2 segment open state");
  }

  // restart_step (checkpoint step, -1 for a fresh run) and run_first_segment (index
  // of the run's first segment) are shared by every segment of a run and identify
  // it; segment_start_step is per segment.
  impl->filename           = segment_path(impl->base_path, segment);
  impl->temporary_filename = temporary_path(impl->filename);
  impl->io->RemoveAttribute("segment_index");
  impl->io->RemoveAttribute("restart_step");
  impl->io->RemoveAttribute("segment_start_step");
  impl->io->RemoveAttribute("run_first_segment");
  impl->io->DefineAttribute<std::int32_t>("segment_index", segment);
  impl->io->DefineAttribute<std::int64_t>("restart_step", impl->info->restart_step);
  impl->io->DefineAttribute<std::int64_t>("segment_start_step", segment_start_step);
  impl->io->DefineAttribute<std::int32_t>("run_first_segment", impl->run_first_segment);

  impl->engine = std::make_unique<adios2::Engine>(
      impl->io->Open(impl->temporary_filename.string(), adios2::Mode::Write));
  impl->next_segment       = segment + 1;
  impl->segment_step_count = 0;
}

void AdiosWriter::begin_step(std::int64_t step, double time)
{
  if (impl->writer_open == false || impl->step_open) {
    throw std::logic_error("invalid ADIOS2 BeginStep state");
  }

  if (impl->engine == nullptr) {
    open_segment(impl->next_segment, step);
  }

  impl->engine->BeginStep();
  if (impl->info->world_rank == 0) {
    impl->engine->Put(*impl->step_variable, &step, adios2::Mode::Sync);
    impl->engine->Put(*impl->time_variable, &time, adios2::Mode::Sync);
  }
  impl->step_open = true;
}

void AdiosWriter::put_global_double(const std::string& name, const Dims& start, const Dims& count,
                                    const double* data, std::size_t size)
{
  auto it = impl->double_variables.find(name);
  if (it == impl->double_variables.end() || impl->step_open == false) {
    throw std::invalid_argument("unknown or inactive ADIOS2 variable: " + name);
  }

  it->second.SetSelection({start, count});
  static const double empty = 0.0;
  impl->engine->Put(it->second, size == 0 ? &empty : data, adios2::Mode::Sync);
}

void AdiosWriter::put_global_int32(const std::string& name, const Dims& start, const Dims& count,
                                   const std::int32_t* data, std::size_t size)
{
  auto it = impl->int32_variables.find(name);
  if (it == impl->int32_variables.end() || impl->step_open == false) {
    throw std::invalid_argument("unknown or inactive ADIOS2 variable: " + name);
  }

  it->second.SetSelection({start, count});
  static const std::int32_t empty = 0;
  impl->engine->Put(it->second, size == 0 ? &empty : data, adios2::Mode::Sync);
}

void AdiosWriter::put_joined_double(const std::string& name, std::size_t count, const double* data)
{
  auto it = impl->double_variables.find(name);
  if (it == impl->double_variables.end() || impl->step_open == false) {
    throw std::invalid_argument("unknown or inactive ADIOS2 variable: " + name);
  }

  const auto current_count = it->second.Count();
  if (current_count.size() != 2) {
    throw std::logic_error("invalid ADIOS2 joined variable dimensions: " + name);
  }
  it->second.SetSelection({{}, {count, current_count[1]}});
  static const double empty = 0.0;
  impl->engine->Put(it->second, count == 0 ? &empty : data, adios2::Mode::Sync);
}

void AdiosWriter::put_joined_float(const std::string& name, std::size_t count, const float* data)
{
  auto it = impl->float_variables.find(name);
  if (it == impl->float_variables.end() || impl->step_open == false) {
    throw std::invalid_argument("unknown or inactive ADIOS2 variable: " + name);
  }

  const auto current_count = it->second.Count();
  if (current_count.size() != 2) {
    throw std::logic_error("invalid ADIOS2 joined variable dimensions: " + name);
  }
  it->second.SetSelection({{}, {count, current_count[1]}});
  static const float empty = 0.0f;
  impl->engine->Put(it->second, count == 0 ? &empty : data, adios2::Mode::Sync);
}

void AdiosWriter::put_joined_uint64(const std::string& name, std::size_t count,
                                    const std::uint64_t* data)
{
  auto it = impl->uint64_variables.find(name);
  if (it == impl->uint64_variables.end() || impl->step_open == false) {
    throw std::invalid_argument("unknown or inactive ADIOS2 variable: " + name);
  }

  it->second.SetSelection({{}, {count}});
  static const std::uint64_t empty = 0;
  impl->engine->Put(it->second, count == 0 ? &empty : data, adios2::Mode::Sync);
}

void AdiosWriter::end_step()
{
  if (impl->engine == nullptr || impl->step_open == false) {
    throw std::logic_error("invalid ADIOS2 EndStep state");
  }
  impl->engine->EndStep();
  impl->step_open = false;
  impl->segment_step_count++;
  if (impl->steps_per_segment > 0 && impl->segment_step_count >= impl->steps_per_segment) {
    rotate();
  }
}

void AdiosWriter::rotate()
{
  if (impl->writer_open == false) {
    throw std::logic_error("invalid ADIOS2 segment rotation state");
  }
  if (impl->step_open) {
    throw std::logic_error("cannot rotate ADIOS2 output during a step");
  }
  if (impl->engine == nullptr) {
    return;
  }

  close_segment();
  impl->segment_step_count = 0;
}

void AdiosWriter::close_segment()
{
  if (impl->engine == nullptr) {
    return;
  }

  std::string error;
  try {
    if (impl->step_open) {
      impl->engine->EndStep();
      impl->step_open = false;
    }
    impl->engine->Close();
  } catch (const std::exception& exception) {
    error = exception.what();
  }
  impl->engine.reset();

  int local_status  = error.empty() ? 1 : 0;
  int global_status = 0;
  MPI_Allreduce(&local_status, &global_status, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

  if (global_status == 0) {
    if (impl->info->world_rank == 0 && error.empty()) {
      error = "ADIOS2 diagnostic close failed on another rank";
    }
    broadcast_rank0_error(error);
  }

  if (impl->info->world_rank == 0) {
    try {
      std::filesystem::rename(impl->temporary_filename, impl->filename);
      nix::sync_directory(impl->filename.parent_path().string());
    } catch (const std::exception& exception) {
      error = exception.what();
    }
  }
  broadcast_rank0_error(error);
}

void AdiosWriter::close()
{
  if (impl->writer_open == false) {
    return;
  }

  try {
    close_segment();
  } catch (...) {
    impl->writer_open = false;
    throw;
  }
  impl->writer_open = false;
}
} // namespace nix
