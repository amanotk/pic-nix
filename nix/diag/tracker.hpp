// -*- C++ -*-
#ifndef _DIAG_TRACKER_HPP_
#define _DIAG_TRACKER_HPP_

#include "chunk.hpp"
#include "diag.hpp"
#include "diag/adios.hpp"
#include "diag/chunk_writer.hpp"
#include "diag/metadata.hpp"
#include "diag/particle_selector.hpp"
#include "nixio.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

NIX_NAMESPACE_BEGIN

///
/// Tracking of particles in two stages: PickupTrackerDiag marks the selected particles by making
/// their ID negative, and TrackerDiag writes the marked particles. The mark is a part of the
/// particle data, and stays with the particle when it moves to another chunk or process and in a
/// checkpoint.
///
/// Packer must give the particles of a species,
///
///   static ParticlePtr& get_particle(chunk_type* chunk, int species);
///

/// The key `species` (default 0) of a diagnostic, or -1 if the run has no particles at all. A
/// species that does not exist is an error.
inline int get_tracker_species(const json& config, int num_species)
{
  const int species = config.value("species", 0);
  if (num_species == 0) {
    return -1;
  }
  if (species < 0 || species >= num_species) {
    throw std::invalid_argument(
        fmt::format("{} diagnostic: species must be between 0 and {}, got {}",
                    config.value("name", std::string{}), num_species - 1, species));
  }
  return species;
}

///
/// @brief Diagnostic for marking tracker particles (see ParticleSelector for the selection)
///
template <typename BaseDiag, typename Packer>
class PickupTrackerDiag : public BaseDiag
{
public:
  using chunk_type = typename BaseDiag::chunk_type;

  static constexpr const char* diag_name        = "pickup_tracker";
  static constexpr const char* legacy_diag_name = "tracer_pickup";

  PickupTrackerDiag(typename BaseDiag::PtrInterface interface) : BaseDiag(diag_name, interface)
  {
  }

  bool match(std::string key) override
  {
    return key == diag_name || key == legacy_diag_name;
  }

  void operator()(json& config) override
  {
    auto data = this->interface->get_data();

    if (this->require_diagnostic(data.curstep, config) == false)
      return;

    const int species = get_tracker_species(config, this->interface->get_num_species());
    if (species < 0)
      return;

    const ParticleSelector is_selected(config);

    for (int i = 0; i < data.chunkvec.size(); i++) {
      auto  chunk    = static_cast<chunk_type*>(data.chunkvec[i].get());
      auto& particle = Packer::get_particle(chunk, species);
      for (int ip = 0; ip < particle->get_Np_active(); ip++) {
        float64* xu = &particle->xu(ip, 0);
        if (is_selected(xu)) {
          mark_tracker_particle(xu);
        }
      }
    }
  }
};

///
/// @brief Diagnostic for writing the marked particles of a species
///
/// The dataset `upNN` of shape [Np, 7] has the position, the velocity and the (negative) 64-bit ID
/// of each particle. With `field = true` the dataset `ebNN` [Np, 6] has the electric and the
/// magnetic field at the same particles, from
///
///   interface->gather_field(chunk_type& chunk, int species, const std::vector<int>& index,
///                           float64* eb);
///
/// With `precision = "single"` the values are 32-bit, and the IDs, which need 64 bits, move to
/// their own dataset `upNN_id` [Np], next to `upNN` [Np, 6]. ADIOS2 output has this layout in both
/// precisions. The particles are in chunk order.
///
template <typename BaseDiag, typename Packer>
class TrackerDiag : public ChunkDiagWriter<BaseDiag, Packer>
{
public:
  using chunk_type = typename BaseDiag::chunk_type;

  static constexpr const char* diag_name        = "tracker";
  static constexpr const char* legacy_diag_name = "tracer";

  /// whether the diagnostic name of a configuration is that of this diagnostic
  static bool match_name(const std::string& key)
  {
    return key == diag_name || key == legacy_diag_name;
  }

  bool match(std::string key) override
  {
    return match_name(key);
  }

protected:
  static constexpr int num_values = Particle::Nc - 1; ///< position and velocity
  static constexpr int num_fields = 6;                ///< electric and magnetic field

  /// marked particles of this process
  struct TrackerData {
    std::vector<float64> xu; ///< position and velocity [Np, num_values]
    std::vector<int64>   id; ///< (negative) ID [Np]
    std::vector<float64> eb; ///< electromagnetic field [Np, num_fields], empty without `field`
  };

  std::map<std::string, std::unique_ptr<AdiosWriter>> adios_writer; ///< for each prefix

  std::string get_tracker_prefix(json& config)
  {
    const std::string default_prefix =
        config.value("name", std::string{}) == legacy_diag_name ? legacy_diag_name : diag_name;
    return this->get_prefix(config, default_prefix);
  }

  static bool is_single_precision(const json& config)
  {
    const std::string precision = config.value("precision", std::string("double"));
    if (precision != "double" && precision != "single") {
      throw std::invalid_argument(
          fmt::format("tracker diagnostic: precision must be double or single, got {}", precision));
    }
    return precision == "single";
  }

  TrackerData collect(int species, bool has_field)
  {
    auto        data = this->interface->get_data();
    TrackerData tracker;

    for (int i = 0; i < data.chunkvec.size(); i++) {
      auto             chunk    = static_cast<chunk_type*>(data.chunkvec[i].get());
      auto&            particle = Packer::get_particle(chunk, species);
      std::vector<int> index;
      for (int ip = 0; ip < particle->get_Np_active(); ip++) {
        const float64* xu = &particle->xu(ip, 0);
        if (is_tracker_particle(xu)) {
          index.push_back(ip);
          tracker.xu.insert(tracker.xu.end(), xu, xu + num_values);
          tracker.id.push_back(get_particle_id(xu));
        }
      }
      if (has_field && index.empty() == false) {
        const size_t offset = tracker.eb.size();
        tracker.eb.resize(offset + index.size() * num_fields);
        this->interface->gather_field(*chunk, species, index, tracker.eb.data() + offset);
      }
    }

    return tracker;
  }

  void write_adios(json& config, int species, bool has_field, bool is_single)
  {
    auto                             data    = this->interface->get_data();
    const auto                       tracker = collect(species, has_field);
    const size_t                     count   = tracker.id.size();
    const std::string                prefix  = get_tracker_prefix(config);
    const std::string                name_xu = fmt::format("up{:02d}", species);
    const std::string                name_eb = fmt::format("eb{:02d}", species);
    const std::vector<std::uint64_t> id(tracker.id.begin(), tracker.id.end());
    auto&                            writer = adios_writer[prefix];

    const auto define = [&](const std::string& name, int width) {
      if (is_single) {
        writer->define_joined_float(name, width, count);
      } else {
        writer->define_joined_double(name, width, count);
      }
    };
    const auto put = [&](const std::string& name, const std::vector<float64>& values) {
      if (is_single) {
        const std::vector<float32> converted(values.begin(), values.end());
        writer->put_joined_float(name, count, converted.data());
      } else {
        writer->put_joined_double(name, count, values.data());
      }
    };

    if (writer == nullptr) {
      writer = std::make_unique<AdiosWriter>(this->info);
      writer->initialize(diag_name, prefix, this->interface->get_configuration());
      define(name_xu, num_values);
      writer->define_joined_uint64(name_xu + "_id", count);
      if (has_field) {
        define(name_eb, num_fields);
      }
      writer->open();
    }

    writer->begin_step(static_cast<std::int64_t>(data.curstep), data.curtime);
    put(name_xu, tracker.xu);
    writer->put_joined_uint64(name_xu + "_id", count, id.data());
    if (has_field) {
      put(name_eb, tracker.eb);
    }
    writer->end_step();
  }

  /// write the rows of all processes, each with width values of type T, as one dataset
  template <typename T>
  void write_dataset(json& dataset, const std::string& name, const std::string& dtype,
                     const std::string& desc, const std::vector<T>& values, int width, size_t& disp)
  {
    Buffer buffer(values.size() * sizeof(T));
    std::copy_n(reinterpret_cast<const uint8_t*>(values.data()), buffer.size, buffer.get());

    const size_t disp0   = disp;
    const size_t nbyte   = this->handler->write(buffer, disp);
    const int64  dims[2] = {static_cast<int64>(nbyte / (width * sizeof(T))), width};
    nixio::put_metadata(dataset, name, dtype, desc, disp0, nbyte, width > 1 ? 2 : 1, dims);
  }

  void write_file(json& config, int species, bool has_field, bool is_single)
  {
    auto       data    = this->interface->get_data();
    const auto tracker = collect(species, has_field);

    size_t      disp    = 0;
    json        dataset = {};
    std::string prefix  = get_tracker_prefix(config);
    std::string dirname = this->format_dirname(prefix);
    std::string fn_data = this->format_filename("", ".data", data.curstep);
    std::string fn_json = this->format_filename("", ".json", data.curstep);

    this->make_sure_directory_exists(dirname + fn_data);
    this->invalidate_json(dirname + fn_json);
    this->open_file(dirname + fn_data, &disp, "w");

    const std::string name_xu = fmt::format("up{:02d}", species);
    const std::string name_eb = fmt::format("eb{:02d}", species);
    const std::string desc_xu = fmt::format("tracker particle species {:02d}", species);
    const std::string desc_id = fmt::format("tracker particle ID species {:02d}", species);
    const std::string desc_eb =
        fmt::format("electromagnetic field at tracker particle species {:02d}", species);

    if (is_single) {
      const std::vector<float32> xu(tracker.xu.begin(), tracker.xu.end());
      const std::vector<float32> eb(tracker.eb.begin(), tracker.eb.end());
      write_dataset(dataset, name_xu, "f4", desc_xu, xu, num_values, disp);
      write_dataset(dataset, name_xu + "_id", "i8", desc_id, tracker.id, 1, disp);
      if (has_field) {
        write_dataset(dataset, name_eb, "f4", desc_eb, eb, num_fields, disp);
      }
    } else {
      // rows of the particle array, with the bits of the ID in the last component
      std::vector<float64> rows(tracker.id.size() * Particle::Nc);
      for (size_t i = 0; i < tracker.id.size(); i++) {
        float64* row = rows.data() + i * Particle::Nc;
        std::copy_n(tracker.xu.data() + i * num_values, num_values, row);
        std::memcpy(row + num_values, &tracker.id[i], sizeof(int64));
      }
      write_dataset(dataset, name_xu, "f8", desc_xu, rows, Particle::Nc, disp);
      if (has_field) {
        write_dataset(dataset, name_eb, "f8", desc_eb, tracker.eb, num_fields, disp);
      }
    }

    this->close_file();

    //
    // output json file
    //
    json root;
    if (this->is_json_required() == true) {
      // meta data
      root["meta"] = make_metadata(diag_name, fn_data, data.curtime, data.curstep);
      // dataset
      root["dataset"] = dataset;
    }
    this->commit_json(dirname + fn_json, root);

    MPI_Barrier(MPI_COMM_WORLD);
  }

public:
  TrackerDiag(typename BaseDiag::PtrInterface interface)
      : ChunkDiagWriter<BaseDiag, Packer>(diag_name, interface)
  {
  }

  void shutdown() override
  {
    for (auto& [prefix, writer] : adios_writer) {
      if (writer != nullptr) {
        writer->close();
      }
    }
  }

  // data packing functor
  void operator()(json& config) override
  {
    if (this->require_diagnostic(this->interface->get_data().curstep, config) == false)
      return;

    const int species = get_tracker_species(config, this->interface->get_num_species());
    if (species < 0)
      return;

    const bool has_field = config.value("field", false);
    const bool is_single = is_single_precision(config);

    if (this->info->iomode == "adios") {
      write_adios(config, species, has_field, is_single);
    } else {
      write_file(config, species, has_field, is_single);
    }
  }
};

NIX_NAMESPACE_END

#endif
