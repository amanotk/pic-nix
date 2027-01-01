// -*- C++ -*-
#ifndef _XTENSOR_PARTICLE_HPP_
#define _XTENSOR_PARTICLE_HPP_

#include "array_types.hpp"
#include "nix.hpp"
#include "particle.hpp"
#include "primitives.hpp"

#include <cstring>
#include <stdexcept>
#include <utility>

NIX_NAMESPACE_BEGIN

class XtensorParticle : public Particle
{
private:
  /// first integer of the packed data without the temporary array; data packed by older versions,
  /// which have the temporary array, start with Np_total, which is not negative
  static constexpr int format_without_xv = -1;

public:
  xt::xtensor<float64, 2> xu;     ///< particle array
  xt::xtensor<float64, 2> xv;     ///< temporary particle array, only valid within a time step
  xt::xtensor<int32, 1>   gindex; ///< index to grid for each particle
  xt::xtensor<int32, 1>   pindex; ///< index to first particle for each cell
  xt::xtensor<int32, 2>   pcount; ///< particle count for each cell

  XtensorParticle() : Particle()
  {
  }

  template <typename T_chunk>
  XtensorParticle(int np_required, T_chunk& chunk) : Particle(chunk)
  {
    allocate(np_required);
  }

  ///
  /// @brief return size in byte
  /// @return size in byte
  ///
  int64_t get_size_byte()
  {
    int64_t size = 0;
    size += xu.size() * sizeof(float64);
    size += xv.size() * sizeof(float64);
    size += gindex.size() * sizeof(int32);
    size += pindex.size() * sizeof(int32);
    size += pcount.size() * sizeof(int32);
    return size;
  }

  ///
  /// @brief initial memory allocation
  ///
  void allocate(int np_required, bool strict = false)
  {
    // actual array size round up to alloc_unit
    Np_total = Particle::round_up_alloc(np_required, strict);

    xu.resize(Particle::to_size(Np_total, Nc));
    xv.resize(Particle::to_size(Np_total, Nc));
    gindex.resize(Particle::to_size(Np_total));
    pindex.resize(Particle::to_size(Ng + 1));
    pcount.resize(Particle::to_size(Ng + 1, nix::simd_width));

    xu.fill(0);
    xv.fill(0);
    gindex.fill(0);
    pindex.fill(0);
    pcount.fill(0);
  }

  ///
  /// @brief resize particle array
  /// @param np_required number of particles that must fit
  /// @note Reallocation is slow, since a large freed array returns to the OS (see memory.hpp), and
  /// the other processes wait for it. The arrays are therefore kept while they are large enough,
  /// but not larger than needed by more than 5 %, and are otherwise allocated with 2 % to spare.
  /// They always have room for np_required particles afterwards, however large it is.
  ///
  void resize(int np_required)
  {
    const int np_min = Particle::round_up_alloc(np_required);
    const int np_max = Particle::round_up_alloc(np_required + np_required / 20);
    const int np_new = Particle::round_up_alloc(np_required + np_required / 50);

    // large enough, and not too large
    if (np_min <= Np_total && Np_total <= np_max) {
      return;
    }

    // smaller than the current active particle number (erroneous!)
    if (np_min <= Np) {
      return;
    }

    //
    // reallocate the particle arrays with a single copy for each
    //
    {
      const std::size_t npu = static_cast<std::size_t>(np_new);
      const std::size_t ncu = static_cast<std::size_t>(Nc);
      realloc_array(xu, Particle::to_size(np_new, Nc),
                    std::min(xu.size(), npu * ncu) * sizeof(float64));
      realloc_array(xv, Particle::to_size(np_new, Nc),
                    std::min(xv.size(), npu * ncu) * sizeof(float64));
      realloc_array(gindex, Particle::to_size(np_new),
                    std::min(gindex.size(), npu) * sizeof(int32));
    }

    // set new total number of particles
    Np_total = np_new;
  }

  ///
  /// @brief swap pointer of particle array with temporary array
  ///
  void swap()
  {
    xu.storage().swap(xv.storage());
  }

  ///
  /// @brief pack data into buffer
  /// @note The temporary array is left out, since it has no meaning between time steps, when the
  /// chunks are saved or sent to another process.
  ///
  int pack(void* buffer, int address)
  {
    int format = format_without_xv;

    // scalar
    address += memcpy_count(buffer, &format, sizeof(int), address, 0);
    address += memcpy_count(buffer, &Np_total, sizeof(int), address, 0);
    address += memcpy_count(buffer, &Np, sizeof(int), address, 0);
    address += memcpy_count(buffer, &Ng, sizeof(int), address, 0);
    address += memcpy_count(buffer, &q, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &m, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &has_xdim, sizeof(bool), address, 0);
    address += memcpy_count(buffer, &has_ydim, sizeof(bool), address, 0);
    address += memcpy_count(buffer, &has_zdim, sizeof(bool), address, 0);
    address += memcpy_count(buffer, &Lbx, sizeof(int), address, 0);
    address += memcpy_count(buffer, &Ubx, sizeof(int), address, 0);
    address += memcpy_count(buffer, &Lby, sizeof(int), address, 0);
    address += memcpy_count(buffer, &Uby, sizeof(int), address, 0);
    address += memcpy_count(buffer, &Lbz, sizeof(int), address, 0);
    address += memcpy_count(buffer, &Ubz, sizeof(int), address, 0);
    address += memcpy_count(buffer, &delx, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &dely, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &delz, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &xmin, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &xmax, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &ymin, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &ymax, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &zmin, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &zmax, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &xmin_global, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &xmax_global, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &ymin_global, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &ymax_global, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &zmin_global, sizeof(float64), address, 0);
    address += memcpy_count(buffer, &zmax_global, sizeof(float64), address, 0);

    // array
    address += memcpy_count(buffer, xu.data(), xu.size() * sizeof(float64), address, 0);
    address += memcpy_count(buffer, gindex.data(), gindex.size() * sizeof(int), address, 0);
    address += memcpy_count(buffer, pindex.data(), pindex.size() * sizeof(int), address, 0);
    address += memcpy_count(buffer, pcount.data(), pcount.size() * sizeof(int), address, 0);

    return address;
  }

  ///
  /// @brief unpack data from buffer
  /// @note The temporary array is zero afterwards, also if the buffer is from an older version.
  ///
  int unpack(void* buffer, int address)
  {
    // the first integer is the format or, in an older version, already Np_total
    int format = 0;
    memcpy_count(&format, buffer, sizeof(int), 0, address);
    if (format < 0) {
      if (format != format_without_xv) {
        throw std::runtime_error("unknown format of the packed particles");
      }
      address += sizeof(int);
    }

    // scalar
    address += memcpy_count(&Np_total, buffer, sizeof(int), 0, address);
    address += memcpy_count(&Np, buffer, sizeof(int), 0, address);
    address += memcpy_count(&Ng, buffer, sizeof(int), 0, address);
    address += memcpy_count(&q, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&m, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&has_xdim, buffer, sizeof(bool), 0, address);
    address += memcpy_count(&has_ydim, buffer, sizeof(bool), 0, address);
    address += memcpy_count(&has_zdim, buffer, sizeof(bool), 0, address);
    address += memcpy_count(&Lbx, buffer, sizeof(int), 0, address);
    address += memcpy_count(&Ubx, buffer, sizeof(int), 0, address);
    address += memcpy_count(&Lby, buffer, sizeof(int), 0, address);
    address += memcpy_count(&Uby, buffer, sizeof(int), 0, address);
    address += memcpy_count(&Lbz, buffer, sizeof(int), 0, address);
    address += memcpy_count(&Ubz, buffer, sizeof(int), 0, address);
    address += memcpy_count(&delx, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&dely, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&delz, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&xmin, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&xmax, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&ymin, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&ymax, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&zmin, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&zmax, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&xmin_global, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&xmax_global, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&ymin_global, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&ymax_global, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&zmin_global, buffer, sizeof(float64), 0, address);
    address += memcpy_count(&zmax_global, buffer, sizeof(float64), 0, address);

    // memory allocation before reading arrays
    allocate(Np_total, true);

    // array
    address += memcpy_count(xu.data(), buffer, xu.size() * sizeof(float64), 0, address);
    if (format != format_without_xv) {
      address += xv.size() * sizeof(float64);
    }
    address += memcpy_count(gindex.data(), buffer, gindex.size() * sizeof(int), 0, address);
    address += memcpy_count(pindex.data(), buffer, pindex.size() * sizeof(int), 0, address);
    address += memcpy_count(pcount.data(), buffer, pcount.size() * sizeof(int), 0, address);

    return address;
  }

  ///
  /// reset particle count
  ///
  void reset_count()
  {
    pcount.fill(0);
  }

  ///
  /// @brief return flat grid index
  ///
  int flatindex(int iz, int iy, int ix)
  {
    const int stride_x = 1;
    const int stride_y = stride_x * (Ubx - Lbx + 2);
    const int stride_z = stride_y * (Uby - Lby + 2);

    return iz * stride_z + iy * stride_y + ix * stride_x;
  }

  ///
  /// @brief increment particle count
  ///
  /// @param[in] ip particle index
  /// @param[in] ii grid index (where the particle resides)
  ///
  void increment(int ip, int ii)
  {
    int jj = ip % nix::simd_width;

    gindex(ip) = ii;
    pcount(ii, jj)++;
  }

  ///
  /// @brief sort particle array
  ///
  /// This routine sorts the particles by cell in place, using pre-computed pcount and gindex. Only
  /// the particles outside the range of their cell are moved, which are few if the array has been
  /// sorted before a small displacement. The order within a cell is not kept.
  /// Out-of-bounds particles are eliminated.
  ///
  void sort()
  {
    //
    // first particle index for each cell; the last one is for out-of-bounds particles
    //
    int count = 0;
    for (int ii = 0; ii < Ng + 1; ii++) {
      pindex(ii) = count;
      for (int jj = 0; jj < nix::simd_width; jj++) {
        count += pcount(ii, jj);
      }
    }
    if (count != Np) {
      throw std::logic_error("sort of particles that have not been counted");
    }

    //
    // rearrange particles
    //
    float64* u = xu.data();
    int32*   g = gindex.data();

    // next(ii) is the first index of cell ii that may not have its final particle yet
    const auto next = [&](int ii) -> int32& { return pcount(ii, 0); };
    for (int ii = 0; ii < Ng + 1; ii++) {
      next(ii) = pindex(ii);
    }

    for (int ii = 0; ii < Ng + 1; ii++) {
      const int end = ii < Ng ? pindex(ii + 1) : Np;

      for (int ip = next(ii); ip < end; ip++) {
        if (g[ip] == ii) {
          continue;
        }

        // take the particle out, and follow the chain of those it displaces until one belongs here
        float64 hand[Nc];
        int     cell = g[ip];
        std::memcpy(hand, &u[Nc * ip], sizeof(hand));
        while (cell != ii) {
          int jp = next(cell);
          while (g[jp] == cell) {
            jp++;
          }
          next(cell) = jp + 1;

          float64 displaced[Nc];
          std::memcpy(displaced, &u[Nc * jp], sizeof(hand));
          std::memcpy(&u[Nc * jp], hand, sizeof(hand));
          std::memcpy(hand, displaced, sizeof(hand));
          std::swap(cell, g[jp]);
        }
        std::memcpy(&u[Nc * ip], hand, sizeof(hand));
        g[ip] = ii;
      }
    }

    // particles contained in the last index are discarded
    Np = pindex(Ng);
  }

  // count particles in each cell
  void count(int Lbp, int Ubp, bool reset, int order)
  {
    using nix::primitives::digitize;

    // notice the half-grid offset of cell boundaries for odd-order shape functions
    const int is_odd        = (order % 2 == 1) ? 1 : 0;
    const int out_of_bounds = Ng;

    const float64 xoffset = xmin - 0.5 * delx * is_odd;
    const float64 yoffset = ymin - 0.5 * dely * is_odd;
    const float64 zoffset = zmin - 0.5 * delz * is_odd;
    const float64 rdx     = 1 / delx;
    const float64 rdy     = 1 / dely;
    const float64 rdz     = 1 / delz;

    // reset count
    if (reset) {
      reset_count();
    }

    for (int ip = Lbp; ip <= Ubp; ip++) {
      int ix = has_xdim ? digitize(xu(ip, 0), xoffset, rdx) : 0;
      int iy = has_ydim ? digitize(xu(ip, 1), yoffset, rdy) : 0;
      int iz = has_zdim ? digitize(xu(ip, 2), zoffset, rdz) : 0;
      int ii = flatindex(iz, iy, ix);

      // take care out-of-bounds particles
      ii = has_xdim && (xu(ip, 0) < xmin || xu(ip, 0) >= xmax) ? out_of_bounds : ii;
      ii = has_ydim && (xu(ip, 1) < ymin || xu(ip, 1) >= ymax) ? out_of_bounds : ii;
      ii = has_zdim && (xu(ip, 2) < zmin || xu(ip, 2) >= zmax) ? out_of_bounds : ii;

      increment(ip, ii);
    }
  }

  void set_boundary_periodic(int Lbp, int Ubp)
  {
    const float64 X1 = xmin_global;
    const float64 X2 = xmax_global;
    const float64 Y1 = ymin_global;
    const float64 Y2 = ymax_global;
    const float64 Z1 = zmin_global;
    const float64 Z2 = zmax_global;
    const float64 X  = has_xdim * (X2 - X1);
    const float64 Y  = has_ydim * (Y2 - Y1);
    const float64 Z  = has_zdim * (Z2 - Z1);

    for (int ip = Lbp; ip <= Ubp; ip++) {
      xu(ip, 0) += (xu(ip, 0) < X1) * X - (xu(ip, 0) >= X2) * X;
      xu(ip, 1) += (xu(ip, 1) < Y1) * Y - (xu(ip, 1) >= Y2) * Y;
      xu(ip, 2) += (xu(ip, 2) < Z1) * Z - (xu(ip, 2) >= Z2) * Z;
    }
  }

private:
  /// @brief reallocate a particle array to a new shape with a single copy
  /// @note semantics follow C realloc(): the new buffer is allocated, the
  /// min(old, new) bytes of old data copied once, and the storage moved in
  /// place (the move-assignment releases the old buffer). Handles both growth
  /// and shrink.
  template <typename T, std::size_t N>
  static void realloc_array(xt::xtensor<T, N>& arr, std::array<std::size_t, N> shape,
                            std::size_t copy_bytes)
  {
    xt::xtensor<T, N> nx;
    nx.resize(shape);
    std::memcpy(nx.data(), arr.data(), copy_bytes);
    arr = std::move(nx);
  }
};

NIX_NAMESPACE_END

#endif
