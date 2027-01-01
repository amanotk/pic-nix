// -*- C++ -*-
#ifndef _NIX_ASCENT_DIAGNOSTIC_HPP_
#define _NIX_ASCENT_DIAGNOSTIC_HPP_

#include "nix/debug.hpp"
#include "nix/diag/ascent/publication.hpp"
#include "nix/diag/ascent/runtime.hpp"

#include <mpi.h>

#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

namespace nix
{
///
/// @brief Optional Ascent in-situ diagnostic
///
/// Builder must define the published data of a module:
///
///   struct Options;                      // switches of the published data (bool) with defaults
///   static constexpr ... option_keys;    // container of {key, bool Options::*}
///
///   static void prepare(interface, options);
///   static AscentPublication build(const std::vector<chunk_type*>& chunks, int cycle,
///                                  float64 time, const json& configuration,
///                                  const Options& options);
///
/// where prepare() updates the data of the chunks before they are published.
///
template <typename BaseDiag, typename Builder>
class AscentDiag : public BaseDiag
{
public:
  using chunk_type = typename BaseDiag::chunk_type;

  static constexpr const char* diag_name = "ascent";

  /// number of Ascent entries in the configuration, of which only one is supported
  static int count_entries(const json& diagnostics)
  {
    int count = 0;
    for (const auto& diagnostic : diagnostics) {
      count += diagnostic.value("name", std::string{}) == diag_name ? 1 : 0;
    }
    return count;
  }

  AscentDiag(typename BaseDiag::PtrInterface interface) : BaseDiag(diag_name, interface)
  {
  }

  void operator()(json& config) override
  {
    auto data = this->interface->get_data();
    if (config.contains("interval") &&
        (!config["interval"].is_number_integer() || config["interval"].get<int64_t>() <= 0)) {
      ERROR << "Ascent diagnostic `interval` must be a positive integer";
      return;
    }
    if (!this->require_diagnostic(data.curstep, config)) {
      return;
    }

    if (!config.contains("actions") || !config["actions"].is_string() ||
        config["actions"].empty()) {
      ERROR << "Ascent diagnostic requires a nonempty string `actions` path";
      return;
    }

    typename Builder::Options options;
    for (const auto& [key, member] : Builder::option_keys) {
      if (config.contains(key) && !config[key].is_boolean()) {
        ERROR << fmt::format("Ascent diagnostic `{}` must be a boolean", key);
        return;
      }
      options.*member = config.value(key, options.*member);
    }

    std::vector<chunk_type*> chunks;
    chunks.reserve(data.chunkvec.size());
    for (auto& chunk : data.chunkvec) {
      chunks.push_back(static_cast<chunk_type*>(chunk.get()));
    }

    const auto actions_path =
        std::filesystem::path(this->info->config_dir) / config["actions"].get<std::string>();
    std::error_code path_error;
    const int       local_actions_valid =
        std::filesystem::is_regular_file(actions_path, path_error) ? 1 : 0;
    int global_actions_valid = 0;
    MPI_Allreduce(&local_actions_valid, &global_actions_valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (global_actions_valid == 0) {
      if (local_actions_valid == 0) {
        ERROR << fmt::format("Ascent actions file is not readable on rank {}: {}",
                             this->info->world_rank, actions_path.string());
      }
      return;
    }

    Builder::prepare(*this->interface, options);

    try {
      auto publication = Builder::build(chunks, data.curstep, data.curtime,
                                        this->interface->get_configuration(), options);
      runtime.publish_execute(publication.node, actions_path);
    } catch (const std::exception& error) {
      ERROR << fmt::format("Ascent diagnostic failed on rank {} for `{}`: {}",
                           this->info->world_rank, actions_path.string(), error.what());
      MPI_Abort(MPI_COMM_WORLD, -1);
    }
  }

  void shutdown() override
  {
    runtime.shutdown();
  }

private:
  AscentRuntime runtime;
};
} // namespace nix

#endif
