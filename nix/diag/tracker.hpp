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

#include <map>
#include <memory>
#include <stdexcept>

NIX_NAMESPACE_BEGIN

///
/// Tracking of particles in two stages: PickupTrackerDiag marks the selected particles by making
/// their ID negative, and TrackerDiag writes the marked particles. The mark is a part of the
/// particle data, and stays with the particle when it moves to another chunk or process and in a
/// checkpoint.
///
/// In addition to the contract of ChunkDiagWriter, Packer must give the particles of a species,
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
/// of each particle; with ADIOS2, `upNN` [Np, 6] and `upNN_id` [Np]. The particles are in chunk
/// order.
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
  // data packer for tracker particles
  class TrackerPacker : public Packer
  {
  private:
    int species;

  public:
    using chunk_data_type = typename Packer::chunk_data_type;

    TrackerPacker(int species) : species(species)
    {
    }

    // the particles are taken from the chunk
    virtual size_t operator()(chunk_data_type data, uint8_t* buffer, int address) override
    {
      return address;
    }

    virtual size_t operator()(chunk_type* chunk, uint8_t* buffer, int address) override
    {
      return this->pack_tracer(Packer::get_particle(chunk, species), buffer, address);
    }
  };

  std::map<std::string, std::unique_ptr<AdiosWriter>> adios_writer; ///< for each prefix

  std::string get_tracker_prefix(json& config)
  {
    const std::string default_prefix =
        config.value("name", std::string{}) == legacy_diag_name ? legacy_diag_name : diag_name;
    return this->get_prefix(config, default_prefix);
  }

  void write_adios(json& config, int species)
  {
    auto                       data   = this->interface->get_data();
    const std::string          prefix = get_tracker_prefix(config);
    const std::string          name   = fmt::format("up{:02d}", species);
    const size_t               width  = Particle::Nc - 1;
    auto&                      writer = adios_writer[prefix];
    std::vector<float64>       values;
    std::vector<std::uint64_t> ids;

    for (int i = 0; i < data.chunkvec.size(); i++) {
      auto  chunk    = static_cast<chunk_type*>(data.chunkvec[i].get());
      auto& particle = Packer::get_particle(chunk, species);
      for (int ip = 0; ip < particle->get_Np_active(); ip++) {
        const float64* xu = &particle->xu(ip, 0);
        if (is_tracker_particle(xu)) {
          values.insert(values.end(), xu, xu + width);
          ids.push_back(static_cast<std::uint64_t>(get_particle_id(xu)));
        }
      }
    }

    if (writer == nullptr) {
      writer = std::make_unique<AdiosWriter>(this->info);
      writer->initialize(diag_name, prefix, this->interface->get_configuration());
      writer->define_joined_double(name, width, ids.size());
      writer->define_joined_uint64(name + "_id", ids.size());
      writer->open();
    }

    writer->begin_step(static_cast<std::int64_t>(data.curstep), data.curtime);
    writer->put_joined_double(name, ids.size(), values.data());
    writer->put_joined_uint64(name + "_id", ids.size(), ids.data());
    writer->end_step();
  }

  void write_file(json& config, int species)
  {
    auto data = this->interface->get_data();

    size_t      disp    = 0;
    json        dataset = {};
    std::string prefix  = get_tracker_prefix(config);
    std::string dirname = this->format_dirname(prefix);
    std::string fn_data = this->format_filename("", ".data", data.curstep);
    std::string fn_json = this->format_filename("", ".json", data.curstep);

    this->make_sure_directory_exists(dirname + fn_data);
    this->invalidate_json(dirname + fn_json);
    this->open_file(dirname + fn_data, &disp, "w");

    {
      // write particles
      auto   packer = TrackerPacker(species);
      size_t disp0  = disp;
      size_t nbyte  = this->write_packed_chunks(packer, data, disp);

      // meta data
      const std::string name    = fmt::format("up{:02d}", species);
      const std::string desc    = fmt::format("tracker particle species {:02d}", species);
      const int         size    = Particle::get_particle_size();
      const int64       dims[2] = {static_cast<int64>(nbyte / size), Particle::Nc};
      nixio::put_metadata(dataset, name, "f8", desc, disp0, nbyte, 2, dims);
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

    if (this->info->iomode == "adios") {
      write_adios(config, species);
    } else {
      write_file(config, species);
    }
  }
};

NIX_NAMESPACE_END

#endif
