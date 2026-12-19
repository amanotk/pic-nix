// -*- C++ -*-
#ifndef _HYBRID_PARTICLE_DIAG_HPP_
#define _HYBRID_PARTICLE_DIAG_HPP_

#include "hybrid/diag/adios_state.hpp"
#include "hybrid/diag/chunk_writer.hpp"

#include "nix/diag/metadata.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace hybrid
{
///
/// Random samples of the particles of every kinetic species (`particle`): for each species
/// `upNN` of shape [Np, 7] (position, velocity and the 64-bit ID stored in the last
/// component). Each rank keeps the fraction `fraction` (default 0.01) of the particles of each
/// chunk, chosen with the rank as random seed; `fraction = 1.0` writes every particle in chunk
/// order. Without kinetic species nothing is written. The format is that of the PIC `particle`
/// diagnostic, including the ADIOS2 output (`application.iomode = "adios"`): for each species
/// the joined arrays `upNN` [Np, 6] (position and velocity) and `upNN_id` [Np] (ID).
///
class ParticleDiag : public HybridChunkDiagWriter
{
public:
  static constexpr const char* diag_name = "particle";

protected:
  /// packer of a random sample of the particles of one species
  class ParticlePacker : public HybridPacker
  {
  private:
    int     species;
    int     seed;
    float64 fraction;

  public:
    ParticlePacker(int species, int seed, float64 fraction)
        : species(species), seed(seed), fraction(fraction)
    {
    }

    /// M of the indices 0, ..., N - 1 in increasing order, randomly chosen if M < N
    static std::vector<int64_t> random_index(int N, int M, int seed)
    {
      std::vector<int64_t> index(N);
      std::iota(index.begin(), index.end(), 0);

      if (M < N) {
        std::mt19937_64 engine(seed);
        std::shuffle(index.begin(), index.end(), engine);
        index.resize(M);
        std::sort(index.begin(), index.end());
      }

      return index;
    }

    virtual size_t operator()(chunk_data_type data, uint8_t* buffer, int address) override
    {
      auto&     particle = data.particles[species];
      const int N        = particle->Np;
      const int M        = std::min(static_cast<int>(N * fraction), N);
      auto      index    = random_index(N, M, seed);
      return pack_particle(particle, index, buffer, address);
    }
  };

  HybridAdiosWriters adios_writers;

  /// write the samples of every species as one ADIOS2 step of prefix
  void write_adios(data_type& data, const std::string& prefix, int num_species, float64 fraction)
  {
    constexpr size_t width = nix::XtensorParticle::Nc - 1;

    std::vector<std::vector<float64>>       values(num_species);
    std::vector<std::vector<std::uint64_t>> ids(num_species);
    for (int is = 0; is < num_species; is++) {
      for (int i = 0; i < data.chunkvec.size(); i++) {
        auto& particle = static_cast<chunk_type*>(data.chunkvec[i].get())->state().particles[is];
        const int N    = particle->Np;
        const int M    = std::min(static_cast<int>(N * fraction), N);
        for (auto ip : ParticlePacker::random_index(N, M, data.thisrank)) {
          for (size_t ic = 0; ic < width; ic++) {
            values[is].push_back(particle->xu(ip, ic));
          }
          std::uint64_t id = 0;
          std::memcpy(&id, &particle->xu(ip, width), sizeof(id));
          ids[is].push_back(id);
        }
      }
    }

    nix::AdiosWriter* writer = adios_writers.find(prefix);
    if (writer == nullptr) {
      writer = &adios_writers.create(prefix, info, diag_name, interface->get_configuration());
      for (int is = 0; is < num_species; is++) {
        const std::string name = fmt::format("up{:02d}", is);
        writer->define_joined_double(name, width, ids[is].size());
        writer->define_joined_uint64(name + "_id", ids[is].size());
      }
      writer->open();
    }

    writer->begin_step(static_cast<std::int64_t>(data.curstep), data.curtime);
    for (int is = 0; is < num_species; is++) {
      const std::string name = fmt::format("up{:02d}", is);
      writer->put_joined_double(name, ids[is].size(), values[is].data());
      writer->put_joined_uint64(name + "_id", ids[is].size(), ids[is].data());
    }
    writer->end_step();
  }

public:
  ParticleDiag(PtrInterface interface) : HybridChunkDiagWriter(diag_name, interface)
  {
  }

  void shutdown() override
  {
    adios_writers.close();
  }

  void operator()(json& config) override
  {
    auto      data        = interface->get_data();
    const int num_species = interface->get_num_species();

    if (num_species == 0 || require_diagnostic(data.curstep, config) == false)
      return;

    const float64 fraction = config.value("fraction", 0.01);
    if (!(fraction >= 0.0 && fraction <= 1.0)) {
      throw std::invalid_argument(
          fmt::format("particle diagnostic: fraction must be between 0 and 1, got {}", fraction));
    }

    if (info->iomode == "adios") {
      write_adios(data, this->get_prefix(config, diag_name), num_species, fraction);
      return;
    }

    size_t      disp    = 0;
    json        dataset = {};
    std::string prefix  = this->get_prefix(config, diag_name);
    std::string dirname = this->format_dirname(prefix);
    std::string fn_data = this->format_filename("", ".data", data.curstep);
    std::string fn_json = this->format_filename("", ".json", data.curstep);

    this->make_sure_directory_exists(dirname + fn_data);
    this->invalidate_json(dirname + fn_json);
    this->open_file(dirname + fn_data, &disp, "w");

    for (int is = 0; is < num_species; is++) {
      auto   packer = ParticlePacker(is, data.thisrank, fraction);
      size_t disp0  = disp;
      size_t nbyte  = this->write_packed_chunks(packer, data, disp);

      std::string name    = fmt::format("up{:02d}", is);
      std::string desc    = fmt::format("particle species {:02d}", is);
      const int   size    = nix::XtensorParticle::get_particle_size();
      const int64 dims[2] = {static_cast<int64>(nbyte / size), nix::XtensorParticle::Nc};
      nixio::put_metadata(dataset, name, "f8", desc, disp0, nbyte, 2, dims);
    }

    this->close_file();

    json root;
    if (this->is_json_required() == true) {
      root["meta"]    = nix::make_metadata(diag_name, fn_data, data.curtime, data.curstep);
      root["dataset"] = dataset;
    }
    this->commit_json(dirname + fn_json, root);

    MPI_Barrier(MPI_COMM_WORLD);
  }
};
} // namespace hybrid

#endif
