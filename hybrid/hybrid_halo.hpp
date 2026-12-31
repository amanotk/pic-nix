// -*- C++ -*-
#ifndef _HYBRID_HALO_HPP_
#define _HYBRID_HALO_HPP_

#include "hybrid.hpp"
#include "nix/halo3d.hpp"

#include "nix/array_types.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>

namespace hybrid
{
/// element strides along z, y, x of a row-major array [z, y, x, ...]
template <typename Array>
std::array<size_t, 3> cell_strides(const Array& array)
{
  const auto& shape = array.shape();
  size_t      cell  = 1;
  for (size_t dim = 3; dim < shape.size(); ++dim) {
    cell *= shape[dim];
  }
  return {shape[1] * shape[2] * cell, shape[2] * cell, cell};
}

///
/// Apply op(pointer, count) to each contiguous row of the cells bound[z, y, x][lower, upper] of
/// a row-major array [z, y, x, ...]; a row holds all trailing components of the cells along x.
///
template <typename Array, typename Op>
void for_each_cell_row(Array& array, const int bound[3][2], Op&& op)
{
  const auto   stride = cell_strides(array);
  const size_t count  = static_cast<size_t>(bound[2][1] - bound[2][0] + 1) * stride[2];
  auto*        base   = array.data() + bound[2][0] * stride[2];
  for (int iz = bound[0][0]; iz <= bound[0][1]; ++iz) {
    for (int iy = bound[1][0]; iy <= bound[1][1]; ++iy) {
      op(base + iz * stride[0] + iy * stride[1], count);
    }
  }
}

///
/// Halo exchange of a cell array [z, y, x, ...] that copies the ghost cells from the neighbors.
///
template <typename Array, typename Chunk>
class CopyHalo3D : public nix::Halo3D<Array, Chunk, true>
{
public:
  using Base = nix::Halo3D<Array, Chunk, true>;
  using Base::Base;
  using Base::chunk;
  using Base::data;

  template <typename BufferPtr>
  bool pack(BufferPtr& mpibuf, int iz, int iy, int ix, int send_bound[3][2], int recv_bound[3][2])
  {
    if (iz == 1 && iy == 1 && ix == 1) {
      return false;
    }

    auto* ptr = static_cast<float64*>(mpibuf->get_send_buffer(iz, iy, ix));
    for_each_cell_row(*data, send_bound, [&](const float64* row, size_t count) {
      std::memcpy(ptr, row, count * sizeof(float64));
      ptr += count;
    });
    mpibuf->sendtype(iz, iy, ix) = MPI_BYTE;
    mpibuf->recvtype(iz, iy, ix) = MPI_BYTE;
    return true;
  }

  template <typename BufferPtr>
  bool unpack(BufferPtr& mpibuf, int iz, int iy, int ix, int send_bound[3][2], int recv_bound[3][2])
  {
    if (iz == 1 && iy == 1 && ix == 1) {
      return false;
    }
    if (chunk->get_nb_rank(iz - 1, iy - 1, ix - 1) == MPI_PROC_NULL) {
      return false;
    }

    const auto* ptr = static_cast<const float64*>(mpibuf->get_recv_buffer(iz, iy, ix));
    for_each_cell_row(*data, recv_bound, [&](float64* row, size_t count) {
      std::memcpy(row, ptr, count * sizeof(float64));
      ptr += count;
    });
    return true;
  }
};

///
/// Halo exchange of the first NumComponents components of a cell array [z, y, x, c] that copies one
/// layer of ghost cells at the faces, all that a difference between neighbors along one dimension
/// reads. The buffers are those of Chunk::set_mpi_buffer_face().
///
template <int NumComponents, typename Array, typename Chunk>
class FaceHalo3D : public nix::Halo3D<Array, Chunk, true>
{
public:
  using Base = nix::Halo3D<Array, Chunk, true>;
  using Base::Base;
  using Base::chunk;
  using Base::data;

  template <typename BufferPtr>
  bool pack(BufferPtr& mpibuf, int iz, int iy, int ix, int send_bound[3][2], int recv_bound[3][2])
  {
    if (mpibuf->send_size(iz, iy, ix) == 0) {
      return false;
    }

    auto* ptr = static_cast<float64*>(mpibuf->get_send_buffer(iz, iy, ix));
    // the interior layer next to the face: the first one of the lower side, the last of the upper
    for_each_cell({iz, iy, ix}, send_bound, 0, [&](const float64* cell) {
      std::copy_n(cell, NumComponents, ptr);
      ptr += NumComponents;
    });
    mpibuf->sendtype(iz, iy, ix) = MPI_BYTE;
    mpibuf->recvtype(iz, iy, ix) = MPI_BYTE;
    return true;
  }

  template <typename BufferPtr>
  bool unpack(BufferPtr& mpibuf, int iz, int iy, int ix, int send_bound[3][2], int recv_bound[3][2])
  {
    if (mpibuf->recv_size(iz, iy, ix) == 0) {
      return false;
    }
    if (chunk->get_nb_rank(iz - 1, iy - 1, ix - 1) == MPI_PROC_NULL) {
      return false;
    }

    const auto* ptr = static_cast<const float64*>(mpibuf->get_recv_buffer(iz, iy, ix));
    // the ghost layer next to the face: the last one of the lower side, the first of the upper
    for_each_cell({iz, iy, ix}, recv_bound, 1, [&](float64* cell) {
      std::copy_n(ptr, NumComponents, cell);
      ptr += NumComponents;
    });
    return true;
  }

private:
  /// apply op to the cells of bound in a single layer normal to the face of direction (0, 1, 2 for
  /// lower, none, upper): the one at bound[...][lower_side] on the lower side, the other one on the
  /// upper side
  template <typename Op>
  void for_each_cell(const std::array<int, 3>& direction, const int bound[3][2], int lower_side,
                     Op&& op)
  {
    int layer[3][2];
    for (int dim = 0; dim < 3; ++dim) {
      const int side = direction[dim] == 0 ? lower_side : 1 - lower_side;
      layer[dim][0]  = direction[dim] == 1 ? bound[dim][0] : bound[dim][side];
      layer[dim][1]  = direction[dim] == 1 ? bound[dim][1] : bound[dim][side];
    }
    for (int iz = layer[0][0]; iz <= layer[0][1]; ++iz) {
      for (int iy = layer[1][0]; iy <= layer[1][1]; ++iy) {
        for (int ix = layer[2][0]; ix <= layer[2][1]; ++ix) {
          op(&(*data)(iz, iy, ix, 0));
        }
      }
    }
  }
};

///
/// Halo exchange of a cell array [z, y, x, ...] that adds the contributions accumulated in the
/// ghost cells of the neighbors to the interior cells (deposited moments).
///
template <typename Array, typename Chunk>
class AccumulateHalo3D : public nix::Halo3D<Array, Chunk, true>
{
public:
  using Base = nix::Halo3D<Array, Chunk, true>;
  using Base::Base;
  using Base::chunk;
  using Base::data;

  template <typename BufferPtr>
  bool pack(BufferPtr& mpibuf, int iz, int iy, int ix, int send_bound[3][2], int recv_bound[3][2])
  {
    if (iz == 1 && iy == 1 && ix == 1) {
      return false;
    }

    auto* ptr = static_cast<float64*>(mpibuf->get_send_buffer(iz, iy, ix));
    for_each_cell_row(*data, recv_bound, [&](const float64* row, size_t count) {
      std::memcpy(ptr, row, count * sizeof(float64));
      ptr += count;
    });
    mpibuf->sendtype(iz, iy, ix) = MPI_BYTE;
    mpibuf->recvtype(iz, iy, ix) = MPI_BYTE;
    return true;
  }

  template <typename BufferPtr>
  bool unpack(BufferPtr& mpibuf, int iz, int iy, int ix, int send_bound[3][2], int recv_bound[3][2])
  {
    if (iz == 1 && iy == 1 && ix == 1) {
      return false;
    }
    if (chunk->get_nb_rank(iz - 1, iy - 1, ix - 1) == MPI_PROC_NULL) {
      return false;
    }

    const auto* ptr = static_cast<const float64*>(mpibuf->get_recv_buffer(iz, iy, ix));
    for_each_cell_row(*data, send_bound, [&](float64* row, size_t count) {
      for (size_t i = 0; i < count; ++i) {
        row[i] += ptr[i];
      }
      ptr += count;
    });
    return true;
  }
};
} // namespace hybrid

#endif
