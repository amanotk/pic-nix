// -*- C++ -*-
#ifndef _HYBRID_ADIOS_STATE_HPP_
#define _HYBRID_ADIOS_STATE_HPP_

#include "hybrid/diag/hybrid_diag.hpp"

#include "nix/diag/adios.hpp"

#include <limits>
#include <map>
#include <memory>
#include <string>

namespace hybrid
{
///
/// ADIOS2 writers of a diagnostic, one per output prefix (`application.iomode = "adios"`):
/// each writes the numbered BP5 datasets `<basedir>/<prefix>/NNNN.bp`. The writer of a prefix
/// is created with its variables at the first output step and closed at shutdown.
///
class HybridAdiosWriters
{
protected:
  std::map<std::string, std::unique_ptr<nix::AdiosWriter>> writers;

public:
  /// the writer of prefix, or nullptr before its first output step
  nix::AdiosWriter* find(const std::string& prefix)
  {
    auto it = writers.find(prefix);
    return it == writers.end() ? nullptr : it->second.get();
  }

  /// create the writer of prefix; the caller defines its variables and opens it
  nix::AdiosWriter& create(const std::string& prefix, std::shared_ptr<nix::Diag::info_type> info,
                           const char* diagnostic, const json& config)
  {
    auto writer = std::make_unique<nix::AdiosWriter>(info);
    writer->initialize(diagnostic, prefix, config);
    return *(writers[prefix] = std::move(writer));
  }

  void close()
  {
    for (auto& [prefix, writer] : writers) {
      writer->close();
    }
  }
};

///
/// Range [first, first + count) of the chunk IDs of this rank. A global ADIOS2 array of the
/// chunks requires each rank to own a contiguous range and the ranks to cover all the chunks;
/// otherwise the run stops.
///
template <typename Data>
std::pair<int, int> adios_local_chunk_range(Data& data)
{
  const int count = data.chunkvec.size();
  int       first = count > 0 ? std::numeric_limits<int>::max() : 0;
  int       last  = count > 0 ? std::numeric_limits<int>::min() : -1;
  for (int i = 0; i < count; i++) {
    const int id = data.chunkvec[i]->get_id();
    first        = std::min(first, id);
    last         = std::max(last, id);
  }

  int valid        = (count == 0 || last - first + 1 == count) ? 1 : 0;
  int global_first = 0;
  int global_last  = 0;
  int global_count = 0;
  MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&first, &global_first, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&last, &global_last, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&count, &global_count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (valid == 0 || global_first != 0 || global_last != data.cdims[3] - 1 ||
      global_count != data.cdims[3]) {
    ERROR << "ADIOS2 output requires contiguous global chunk ownership";
    MPI_Abort(MPI_COMM_WORLD, -1);
  }

  return {first, count};
}
} // namespace hybrid

#endif
