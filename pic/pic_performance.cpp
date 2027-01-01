// -*- C++ -*-
#include "pic_performance.hpp"

#include <algorithm>
#include <cassert>

namespace
{
constexpr std::array<const char*, PicPerformance::NumPhases> phase_names = {
    "advance", "current_field", "particle_probe", "particle_exchange", "field_exchange"};

constexpr std::array<const char*, PicPerformance::NumOperations> operation_names = {
    "current_begin",    "particle_begin", "current_waitall", "field_begin",   "particle_probe",
    "particle_waitall", "field_waitall",  "current_poll",    "particle_poll", "field_poll",
};

constexpr int push_metric_count      = 2;
constexpr int phase_metric_count     = 3;
constexpr int operation_metric_count = 3;
constexpr int operation_metric_offset =
    push_metric_count + PicPerformance::NumPhases * phase_metric_count;
constexpr int metric_count =
    operation_metric_offset + PicPerformance::NumOperations * operation_metric_count;
} // namespace

bool PicPerformance::configure(const nix::json& application)
{
  return schedule.configure(application);
}

bool PicPerformance::begin_step(int step, int nthread)
{
  sampling = schedule.is_sample(step);
  if (sampling == false) {
    return false;
  }

  thread_timing.assign(nthread, {});
  parallel_threads = nthread;
  return true;
}

void PicPerformance::set_parallel_threads(int nthread)
{
  assert(nthread > 0 && nthread <= static_cast<int>(thread_timing.size()));
  parallel_threads = nthread;
}

void PicPerformance::record_chunk(Phase phase, nix::float64 elapsed)
{
  if (sampling == false) {
    return;
  }

  int thread = nix::get_thread_num();

  int index = phase_index(phase);
  thread_timing[thread].busy[index] += elapsed;
  thread_timing[thread].max_chunk[index] =
      std::max(thread_timing[thread].max_chunk[index], elapsed);
}

void PicPerformance::record_phase_wall(Phase phase, nix::float64 elapsed)
{
  if (sampling == false) {
    return;
  }

  int thread = nix::get_thread_num();

  thread_timing[thread].wall[phase_index(phase)] = elapsed;
}

void PicPerformance::record_operation(Operation operation, nix::float64 elapsed)
{
  record_operation_summary(operation, elapsed, elapsed);
}

void PicPerformance::begin_chunk(Phase phase)
{
  if (sampling == false) {
    return;
  }

  int thread = nix::get_thread_num();

  thread_timing[thread].begin_chunk[phase_index(phase)] = nix::wall_clock();
}

void PicPerformance::end_chunk(Phase phase)
{
  if (sampling == false) {
    return;
  }

  int thread = nix::get_thread_num();

  record_chunk(phase, nix::wall_clock() - thread_timing[thread].begin_chunk[phase_index(phase)]);
}

void PicPerformance::begin_wall(Phase phase)
{
  if (sampling == false) {
    return;
  }

  int thread = nix::get_thread_num();

  thread_timing[thread].begin_wall[phase_index(phase)] = nix::wall_clock();
}

void PicPerformance::end_wall(Phase phase)
{
  if (sampling == false) {
    return;
  }

  int thread = nix::get_thread_num();

  record_phase_wall(phase,
                    nix::wall_clock() - thread_timing[thread].begin_wall[phase_index(phase)]);
}

void PicPerformance::begin_operation(Operation operation)
{
  if (sampling == false) {
    return;
  }

  int thread = nix::get_thread_num();

  thread_timing[thread].begin_operation[operation_index(operation)] = nix::wall_clock();
}

void PicPerformance::end_operation(Operation operation)
{
  if (sampling == false) {
    return;
  }

  int thread = nix::get_thread_num();

  record_operation(operation,
                   nix::wall_clock() -
                       thread_timing[thread].begin_operation[operation_index(operation)]);
}

void PicPerformance::record_operation_summary(Operation operation, nix::float64 total,
                                              nix::float64 max_call)
{
  if (sampling == false) {
    return;
  }

  int thread = nix::get_thread_num();

  int index = operation_index(operation);
  thread_timing[thread].operation_total[index] += total;
  thread_timing[thread].operation_max_call[index] =
      std::max(thread_timing[thread].operation_max_call[index], max_call);
}

nix::json PicPerformance::finish_step(nix::float64 local_push, nix::float64 barrier_wait,
                                      MPI_Comm comm)
{
  if (sampling == false) {
    return {};
  }

  std::array<nix::float64, metric_count> local{};
  local[0] = local_push;
  local[1] = barrier_wait;

  for (int phase = 0; phase < NumPhases; phase++) {
    nix::float64 wall      = 0.0;
    nix::float64 busy      = 0.0;
    nix::float64 max_chunk = 0.0;

    for (int thread = 0; thread < parallel_threads; thread++) {
      const auto& timing = thread_timing[thread];
      wall               = std::max(wall, timing.wall[phase]);
      busy += timing.busy[phase];
      max_chunk = std::max(max_chunk, timing.max_chunk[phase]);
    }

    int base        = push_metric_count + phase * phase_metric_count;
    local[base + 0] = wall;
    local[base + 1] = wall > 0.0 ? busy / (parallel_threads * wall) : 0.0;
    local[base + 2] = max_chunk;
  }

  for (int operation = 0; operation < NumOperations; operation++) {
    nix::float64 total      = 0.0;
    nix::float64 thread_max = 0.0;
    nix::float64 max_call   = 0.0;

    for (int thread = 0; thread < parallel_threads; thread++) {
      const auto& timing = thread_timing[thread];
      total += timing.operation_total[operation];
      thread_max = std::max(thread_max, timing.operation_total[operation]);
      max_call   = std::max(max_call, timing.operation_max_call[operation]);
    }

    int base        = operation_metric_offset + operation * operation_metric_count;
    local[base + 0] = total;
    local[base + 1] = thread_max;
    local[base + 2] = max_call;
  }

  int rank = 0;
  int size = 0;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  std::vector<nix::float64> gathered;
  if (rank == 0) {
    gathered.resize(size * metric_count);
  }

  MPI_Gather(local.data(), metric_count, MPI_DOUBLE, rank == 0 ? gathered.data() : nullptr,
             metric_count, MPI_DOUBLE, 0, comm);

  sampling = false;
  if (rank != 0) {
    return {};
  }

  const auto metric_values = [&](int metric) {
    std::vector<nix::float64> values(size);
    for (int process = 0; process < size; process++) {
      values[process] = gathered[process * metric_count + metric];
    }
    return values;
  };

  nix::json result = {
      {"schema_version", 3},
      {"push",
       {
           {"local", nix::summarize_ranks(metric_values(0))},
           {"barrier", nix::summarize_ranks(metric_values(1))},
       }},
      {"phase", nix::json::object()},
      {"operation", nix::json::object()},
  };

  for (int phase = 0; phase < NumPhases; phase++) {
    int base                            = push_metric_count + phase * phase_metric_count;
    result["phase"][phase_names[phase]] = {
        {"wall", nix::summarize_ranks(metric_values(base + 0))},
        {"omp_efficiency", nix::summarize_ranks(metric_values(base + 1))},
        {"max_chunk", nix::summarize_ranks(metric_values(base + 2))},
    };
  }

  for (int operation = 0; operation < NumOperations; operation++) {
    int base = operation_metric_offset + operation * operation_metric_count;
    result["operation"][operation_names[operation]] = {
        {"total", nix::summarize_ranks(metric_values(base + 0))},
        {"thread_max", nix::summarize_ranks(metric_values(base + 1))},
        {"max_call", nix::summarize_ranks(metric_values(base + 2))},
    };
  }

  return result;
}
