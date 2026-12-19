// -*- C++ -*-
#ifndef _HYBRID_GRID_DIAG_HPP_
#define _HYBRID_GRID_DIAG_HPP_

#include "hybrid/diag/adios_state.hpp"
#include "hybrid/diag/chunk_writer.hpp"
#include "hybrid/diag/hybrid_diag.hpp"

#include "nix/diag/metadata.hpp"

#include <initializer_list>
#include <string>
#include <vector>

namespace hybrid
{
///
/// Base of the diagnostics that write cell arrays of every chunk: each output step is a raw
/// data file `<prefix>/<step>.data` with its JSON metadata `<prefix>/<step>.json`. A dataset
/// has the shape [chunk, nz, ny, nx, components...] of the chunk interior. With
/// `application.iomode = "adios"`, each dataset is instead a global ADIOS2 array of the same
/// shape and name in `<prefix>/NNNN.bp`.
///
class HybridGridDiag : public HybridChunkDiagWriter
{
protected:
  /// dataset of this rank waiting to be written to ADIOS2 at the end of the output step
  struct AdiosDataset {
    std::string            name;
    nix::AdiosWriter::Dims count; ///< [chunks of this rank, nz, ny, nx, components...]
    std::vector<float64>   values;
  };

  HybridAdiosWriters        adios_writers;
  std::vector<AdiosDataset> adios_datasets;

  bool is_adios() const
  {
    return info->iomode == "adios";
  }

  /// pack the interior of an array of every chunk of this rank
  template <typename Select>
  std::vector<float64> pack_local_chunks(data_type& data)
  {
    auto   packer = ArrayPacker<Select>();
    size_t nbyte  = 0;
    for (int i = 0; i < data.chunkvec.size(); i++) {
      nbyte += packer(static_cast<chunk_type*>(data.chunkvec[i].get())->state(), nullptr, 0);
    }

    std::vector<float64> values(nbyte / sizeof(float64));
    for (int i = 0, address = 0; i < data.chunkvec.size(); i++) {
      address = packer(static_cast<chunk_type*>(data.chunkvec[i].get())->state(),
                       reinterpret_cast<uint8_t*>(values.data()), address);
    }
    return values;
  }

  /// write the datasets collected by write_dataset as one ADIOS2 step of prefix
  void write_adios_step(data_type& data, const std::string& prefix, const char* diag_name)
  {
    const auto [first, count] = adios_local_chunk_range(data);

    nix::AdiosWriter* writer = adios_writers.find(prefix);
    if (writer == nullptr) {
      writer = &adios_writers.create(prefix, info, diag_name, interface->get_configuration());
      for (auto& dataset : adios_datasets) {
        auto shape = dataset.count;
        auto start = nix::AdiosWriter::Dims(dataset.count.size(), 0);
        shape[0]   = static_cast<size_t>(data.cdims[3]);
        start[0]   = static_cast<size_t>(first);
        writer->define_global_double(dataset.name, shape, start, dataset.count);
      }
      writer->open();
    }

    writer->begin_step(static_cast<std::int64_t>(data.curstep), data.curtime);
    for (auto& dataset : adios_datasets) {
      auto start = nix::AdiosWriter::Dims(dataset.count.size(), 0);
      start[0]   = static_cast<size_t>(first);
      writer->put_global_double(dataset.name, start, dataset.count, dataset.values.data(),
                                dataset.values.size());
    }
    writer->end_step();
    adios_datasets.clear();
  }

  /// packer of the interior of a chunk array selected by Select(StateView&)
  template <typename Select>
  class ArrayPacker : public HybridPacker
  {
  public:
    virtual size_t operator()(chunk_data_type data, uint8_t* buffer, int address) override
    {
      return pack_array_raw(Select{}(data), data, buffer, address);
    }
  };

  /// write the interior of an array of every chunk and add its metadata to dataset
  template <typename Select>
  void write_dataset(data_type& data, size_t& disp, json& dataset, const char* name,
                     const char* desc, std::initializer_list<int> components)
  {
    const int64 nz = data.ndims[0] / data.cdims[0];
    const int64 ny = data.ndims[1] / data.cdims[1];
    const int64 nx = data.ndims[2] / data.cdims[2];

    if (is_adios()) {
      nix::AdiosWriter::Dims count = {data.chunkvec.size(), static_cast<size_t>(nz),
                                      static_cast<size_t>(ny), static_cast<size_t>(nx)};
      for (int component : components) {
        count.push_back(static_cast<size_t>(component));
      }
      adios_datasets.push_back({name, count, pack_local_chunks<Select>(data)});
      return;
    }

    size_t esize = static_cast<size_t>(nz * ny * nx) * sizeof(float64);
    for (int component : components) {
      esize *= static_cast<size_t>(component);
    }

    auto   packer = ArrayPacker<Select>();
    size_t disp0  = disp;
    size_t nbyte  = this->write_packed_chunks(packer, data, disp);

    std::vector<int64> dims = {static_cast<int64>(nbyte / esize), nz, ny, nx};
    for (int component : components) {
      dims.push_back(component);
    }
    nixio::put_metadata(dataset, name, "f8", desc, disp0, nbyte, static_cast<int>(dims.size()),
                        dims.data());
  }

  /// write one output step: write_datasets(data, disp, dataset) writes the datasets
  template <typename WriteDatasets>
  void write_output(json& config, const char* diag_name, WriteDatasets&& write_datasets)
  {
    auto data = interface->get_data();

    if (require_diagnostic(data.curstep, config) == false)
      return;

    size_t      disp    = 0;
    json        dataset = {};
    std::string prefix  = this->get_prefix(config, diag_name);

    if (is_adios()) {
      write_datasets(data, disp, dataset);
      write_adios_step(data, prefix, diag_name);
      return;
    }

    std::string dirname = this->format_dirname(prefix);
    std::string fn_data = this->format_filename("", ".data", data.curstep);
    std::string fn_json = this->format_filename("", ".json", data.curstep);

    this->make_sure_directory_exists(dirname + fn_data);
    this->invalidate_json(dirname + fn_json);
    this->open_file(dirname + fn_data, &disp, "w");

    write_datasets(data, disp, dataset);

    this->close_file();

    auto chunk_id_range = this->get_chunk_id_range(data);

    json root;
    if (this->is_json_required() == true) {
      root["meta"] =
          nix::make_metadata(diag_name, fn_data, data.curtime, data.curstep, chunk_id_range);
      root["dataset"] = dataset;
    }
    this->commit_json(dirname + fn_json, root);

    MPI_Barrier(MPI_COMM_WORLD);
  }

public:
  using HybridChunkDiagWriter::HybridChunkDiagWriter;

  void shutdown() override
  {
    adios_writers.close();
  }
};
} // namespace hybrid

#endif
