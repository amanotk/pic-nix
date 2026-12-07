// -*- C++ -*-
#ifndef _DIAG_METADATA_HPP_
#define _DIAG_METADATA_HPP_

#include "nix.hpp"
#include "nixio.hpp"

NIX_NAMESPACE_BEGIN

/// make common diagnostic metadata
///
/// `diagnostic` is the name of the diagnostic that wrote the file (e.g. "field" or
/// "tracker"); readers use it instead of guessing from the output prefix.
inline json make_metadata(std::string diagnostic, std::string rawfile, float64 time, int step)
{
  json meta          = {};
  meta["diagnostic"] = diagnostic;
  meta["endian"]     = nix::get_endian_flag();
  meta["rawfile"]    = rawfile;
  meta["layout"]     = nix::ARRAY_LAYOUT;
  meta["time"]       = time;
  meta["step"]       = step;
  return meta;
}

/// make common diagnostic metadata with chunk id range
inline json make_metadata(std::string diagnostic, std::string rawfile, float64 time, int step,
                          const std::vector<int>& chunk_id_range)
{
  json meta              = make_metadata(diagnostic, rawfile, time, step);
  meta["chunk_id_range"] = chunk_id_range;
  return meta;
}

NIX_NAMESPACE_END

#endif
