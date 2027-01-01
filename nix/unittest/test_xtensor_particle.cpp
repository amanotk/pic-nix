// -*- C++ -*-

#include "xtensor/xtensor_particle.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace nix::typedefs;
using namespace nix::primitives;
using Particle     = nix::XtensorParticle;
using uniform_rand = std::uniform_real_distribution<float64>;

class MockChunk
{
private:
  int     boundary_margin;
  int     Nx;
  int     Ny;
  int     Nz;
  float64 delh;

public:
  MockChunk(int Nz, int Ny, int Nx) : boundary_margin(1), Nz(Nz), Ny(Ny), Nx(Nx), delh(1.0)
  {
  }

  int get_boundary_margin() const
  {
    return boundary_margin;
  }

  bool has_xdim() const
  {
    return Nx > 1;
  }

  bool has_ydim() const
  {
    return Ny > 1;
  }

  bool has_zdim() const
  {
    return Nz > 1;
  }

  float64 get_delx() const
  {
    return delh;
  }

  float64 get_dely() const
  {
    return delh;
  }

  float64 get_delz() const
  {
    return delh;
  }

  auto get_xbound() const
  {
    return std::pair(boundary_margin, Nx - 1 + boundary_margin);
  }

  auto get_ybound() const
  {
    return std::pair(boundary_margin, Ny - 1 + boundary_margin);
  }

  auto get_zbound() const
  {
    return std::pair(boundary_margin, Nz - 1 + boundary_margin);
  }

  auto get_xrange() const
  {
    float64 xmin = -std::numeric_limits<float64>::max();
    float64 xmax = +std::numeric_limits<float64>::max();

    if (has_xdim()) {
      xmin = 0.0;
      xmax = delh * Nx;
    }

    return std::pair(xmin, xmax);
  }

  auto get_yrange() const
  {
    float64 ymin = -std::numeric_limits<float64>::max();
    float64 ymax = +std::numeric_limits<float64>::max();

    if (has_ydim()) {
      ymin = 0.0;
      ymax = delh * Ny;
    }

    return std::pair(ymin, ymax);
  }

  auto get_zrange() const
  {
    float64 zmin = -std::numeric_limits<float64>::max();
    float64 zmax = +std::numeric_limits<float64>::max();

    if (has_zdim()) {
      zmin = 0.0;
      zmax = delh * Nz;
    }

    return std::pair(zmin, zmax);
  }

  auto get_xrange_global() const
  {
    return std::pair(0.0, delh * Nx);
  }

  auto get_yrange_global() const
  {
    return std::pair(0.0, delh * Ny);
  }

  auto get_zrange_global() const
  {
    return std::pair(0.0, delh * Nz);
  }
};

/// particles with random positions up to a cell outside of the chunk, and with their number as ID
Particle make_particle(MockChunk& chunk, int Np, std::mt19937_64& engine)
{
  Particle particle(Np, chunk);
  particle.Np = Np;
  uniform_rand rand(-1.0, 1.0);

  const auto position = [&](auto range, float64 delta) {
    return uniform_rand(range.first - delta, range.second + delta)(engine);
  };
  for (int ip = 0; ip < Np; ip++) {
    particle.xu(ip, 0) = chunk.has_xdim() ? position(chunk.get_xrange(), chunk.get_delx()) : 0;
    particle.xu(ip, 1) = chunk.has_ydim() ? position(chunk.get_yrange(), chunk.get_dely()) : 0;
    particle.xu(ip, 2) = chunk.has_zdim() ? position(chunk.get_zrange(), chunk.get_delz()) : 0;
    for (int k = 3; k < 6; k++) {
      particle.xu(ip, k) = rand(engine);
    }
    particle.xu(ip, 6) = ip;
  }
  return particle;
}

/// count and sort, and check the result against the particles before
void check_sort(Particle& particle, int order)
{
  using Values = std::array<float64, Particle::Nc>;

  const auto values = [&](int ip) {
    Values v;
    std::copy_n(&particle.xu(ip, 0), v.size(), v.begin());
    return v;
  };

  particle.count(0, particle.Np - 1, true, order);

  // the particles of each cell in the order of their IDs, without those out of bounds
  std::vector<std::vector<Values>> expected(particle.Ng);
  int                              number = 0;
  for (int ip = 0; ip < particle.Np; ip++) {
    if (particle.gindex(ip) != particle.Ng) {
      expected[particle.gindex(ip)].push_back(values(ip));
      number++;
    }
  }

  particle.sort();

  REQUIRE(particle.Np == number);
  REQUIRE(particle.pindex(0) == 0);
  REQUIRE(particle.pindex(particle.Ng) == number);

  const auto by_id = [](const Values& a, const Values& b) { return a[6] < b[6]; };
  bool       match = true;
  for (int ii = 0; ii < particle.Ng; ii++) {
    std::vector<Values> actual;
    for (int ip = particle.pindex(ii); ip < particle.pindex(ii + 1); ip++) {
      actual.push_back(values(ip));
      match = match && particle.gindex(ip) == ii;
    }
    std::sort(actual.begin(), actual.end(), by_id);
    std::sort(expected[ii].begin(), expected[ii].end(), by_id);
    match = match && actual == expected[ii];
  }
  REQUIRE(match);
}

//
// create particle
//
TEST_CASE("CreateParticle")
{
  const int Np = 1000;
  const int Nx = 8;
  const int Ny = 8;
  const int Nz = 8;
  const int Ng = (Nx + 2) * (Ny + 2) * (Nz + 2);

  MockChunk chunk(Nz, Ny, Nx);
  Particle  particle(Np, chunk);
  particle.Np = Np;

  // check array size
  REQUIRE(particle.xu.size() == static_cast<size_t>(particle.Np_total) * Particle::Nc);
  REQUIRE(particle.xv.size() == static_cast<size_t>(particle.Np_total) * Particle::Nc);
  REQUIRE(particle.gindex.size() == static_cast<size_t>(particle.Np_total));
  REQUIRE(particle.pindex.size() == Ng + 1);
  REQUIRE(particle.pcount.size() == (Ng + 1) * nix::simd_width);

  // check particle data
  REQUIRE(xt::allclose(particle.xu, 0.0));
  REQUIRE(xt::allclose(particle.xv, 0.0));
}

//
// resize particle
//
TEST_CASE("ResizeParticle")
{
  MockChunk chunk(4, 4, 4);
  Particle  particle(1000, chunk);

  // number the active particles, and check that they survive a resize
  const auto set_values = [&]() {
    for (int ip = 0; ip < particle.Np; ip++) {
      for (int k = 0; k < Particle::Nc; k++) {
        particle.xu(ip, k) = ip * Particle::Nc + k;
      }
      particle.gindex(ip) = ip;
    }
  };
  const auto check = [&](int np_required) {
    const size_t capacity = particle.Np_total;
    REQUIRE(particle.Np_total >= np_required);
    REQUIRE(particle.Np_total <= Particle::round_up_alloc(np_required + np_required / 20));
    REQUIRE(particle.xu.size() == capacity * Particle::Nc);
    REQUIRE(particle.xv.size() == capacity * Particle::Nc);
    REQUIRE(particle.gindex.size() == capacity);
    bool match = true;
    for (int ip = 0; ip < particle.Np; ip++) {
      for (int k = 0; k < Particle::Nc; k++) {
        match = match && particle.xu(ip, k) == ip * Particle::Nc + k;
      }
      match = match && particle.gindex(ip) == ip;
    }
    REQUIRE(match);
  };

  SECTION("always enough room, also for sudden bursts")
  {
    std::mt19937_64 engine(1234);
    uniform_rand    rand(0.0, 1.0);

    particle.Np = 1000;
    for (int i = 0; i < 300; i++) {
      set_values();
      // mostly small fluctuations, sometimes many times more particles
      const float64 ratio    = i % 10 == 0 ? 20.0 * rand(engine) : 0.1 * rand(engine);
      const int     incoming = static_cast<int>(ratio * particle.Np);
      particle.resize(particle.Np + incoming);
      check(particle.Np + incoming);
      // some of them stay
      particle.Np = 1 + static_cast<int>(rand(engine) * std::min(particle.Np + incoming, 20000));
    }
  }

  SECTION("the arrays are kept for small fluctuations")
  {
    particle.Np = 90000;
    particle.resize(100000);
    const float64* data = particle.xu.data();
    for (int np : {101000, 99000, 101900, 98000, 100000}) {
      particle.resize(np);
      REQUIRE(particle.xu.data() == data);
    }
  }

  SECTION("the arrays shrink")
  {
    particle.Np = 10;
    particle.resize(100000);
    particle.resize(5000);
    set_values();
    check(5000);
    // smaller than the number of active particles
    particle.Np = 5000;
    particle.resize(100);
    REQUIRE(particle.Np_total >= 5000);
  }
}

//
// swap particle
//
TEST_CASE("SwapParticle")
{
  const int Np = 1000;
  const int Nx = 8;
  const int Ny = 8;
  const int Nz = 8;

  MockChunk chunk(Nz, Ny, Nx);
  Particle  particle(Np, chunk);
  particle.Np = Np;

  float64* ptr1 = particle.xu.data();
  float64* ptr2 = particle.xv.data();

  // set random number
  {
    std::random_device seed;
    std::mt19937_64    engine(seed());
    uniform_rand       rand(0.0, 1.0);

    for (int i = 0; i < Np * Particle::Nc; i++) {
      ptr1[i] = rand(engine);
      ptr2[i] = rand(engine);
    }
  }

  // before swap
  REQUIRE(particle.xu.data() == ptr1);
  REQUIRE(std::equal(particle.xu.begin(), particle.xu.end(), ptr1));
  REQUIRE(particle.xv.data() == ptr2);
  REQUIRE(std::equal(particle.xv.begin(), particle.xv.end(), ptr2));

  // swap xu and xv
  particle.swap();

  // after swap
  REQUIRE(particle.xu.data() == ptr2);
  REQUIRE(std::equal(particle.xu.begin(), particle.xu.end(), ptr2));
  REQUIRE(particle.xv.data() == ptr1);
  REQUIRE(std::equal(particle.xv.begin(), particle.xv.end(), ptr1));
}

TEST_CASE("CountParticle")
{
  // cells start at the faces for an even order, and at the cell centers for an odd one
  const int order  = GENERATE(1, 2, 3, 4);
  const int is_odd = order % 2;

  std::mt19937_64 engine(1);
  MockChunk       chunk(4, 6, 8);
  Particle        particle = make_particle(chunk, 5000, engine);

  particle.count(0, particle.Np - 1, true, order);
  int number = 0;
  for (int ip = 0; ip < particle.Np; ip++) {
    const float64 x = particle.xu(ip, 0);
    const float64 y = particle.xu(ip, 1);
    const float64 z = particle.xu(ip, 2);
    if (x < 0 || x >= 8 || y < 0 || y >= 6 || z < 0 || z >= 4) {
      REQUIRE(particle.gindex(ip) == particle.Ng);
      continue;
    }
    const int ix = static_cast<int>(std::floor(x + 0.5 * is_odd));
    const int iy = static_cast<int>(std::floor(y + 0.5 * is_odd));
    const int iz = static_cast<int>(std::floor(z + 0.5 * is_odd));
    REQUIRE(particle.gindex(ip) == ix + 9 * (iy + 7 * iz));
    number++;
  }
  REQUIRE(number > 0);
  REQUIRE(number < particle.Np);
}

TEST_CASE("SortParticle")
{
  const Dims3D dims  = GENERATE(Dims3D{1, 1, 8}, Dims3D{1, 1, 256}, Dims3D{1, 8, 16},
                                Dims3D{1, 16, 8}, Dims3D{8, 8, 16}, Dims3D{16, 8, 8});
  const int    Np    = GENERATE(1, 100, 1000, 10000);
  const int    order = GENERATE(1, 2);

  std::mt19937_64 engine(Np + order);
  MockChunk       chunk(dims[0], dims[1], dims[2]);
  Particle        particle = make_particle(chunk, Np, engine);

  // from a random order, and then after small displacements of the sorted particles
  check_sort(particle, order);
  for (int step = 0; step < 3; step++) {
    for (int ip = 0; ip < particle.Np; ip++) {
      for (int k = 0; k < 3; k++) {
        particle.xu(ip, k) += 0.1 * particle.xu(ip, k + 3);
      }
    }
    check_sort(particle, order);
  }

  // sorted particles stay where they are
  const auto before = particle.xu;
  particle.count(0, particle.Np - 1, true, order);
  particle.sort();
  REQUIRE(particle.xu == before);
}

TEST_CASE("SortParticleSpecialCases")
{
  std::mt19937_64 engine(1);
  MockChunk       chunk(1, 1, 8);
  Particle        particle = make_particle(chunk, 100, engine);

  SECTION("no particle")
  {
    particle.Np = 0;
    check_sort(particle, 2);
  }
  SECTION("all particles in one cell")
  {
    for (int ip = 0; ip < particle.Np; ip++) {
      particle.xu(ip, 0) = 3.5;
    }
    check_sort(particle, 2);
    REQUIRE(particle.Np == 100);
  }
  SECTION("all particles out of bounds")
  {
    for (int ip = 0; ip < particle.Np; ip++) {
      particle.xu(ip, 0) = -0.5;
    }
    check_sort(particle, 2);
    REQUIRE(particle.Np == 0);
  }
  SECTION("particles that have not been counted")
  {
    particle.count(0, particle.Np - 2, true, 2);
    REQUIRE_THROWS_AS(particle.sort(), std::logic_error);
  }
}

TEST_CASE("XtensorParticle pack leaves out the temporary array")
{
  MockChunk chunk(1, 4, 8);
  Particle  particle(100, chunk);
  particle.Np = 90;
  particle.q  = -1.5;
  particle.m  = 2.5;
  for (size_t i = 0; i < particle.xu.size(); i++) {
    particle.xu.data()[i] = 0.5 * i;
    particle.xv.data()[i] = -1.0 - i;
  }
  for (size_t i = 0; i < particle.gindex.size(); i++) {
    particle.gindex.data()[i] = i;
  }
  for (size_t i = 0; i < particle.pindex.size(); i++) {
    particle.pindex.data()[i] = 2 * i;
  }
  for (size_t i = 0; i < particle.pcount.size(); i++) {
    particle.pcount.data()[i] = 3 * i;
  }

  const auto require_restored = [&](Particle& restored) {
    REQUIRE(restored.Np_total == particle.Np_total);
    REQUIRE(restored.Np == particle.Np);
    REQUIRE(restored.Ng == particle.Ng);
    REQUIRE(restored.q == particle.q);
    REQUIRE(restored.m == particle.m);
    REQUIRE(restored.ymax_global == particle.ymax_global);
    REQUIRE(xt::all(xt::equal(restored.xu, particle.xu)));
    REQUIRE(xt::all(xt::equal(restored.gindex, particle.gindex)));
    REQUIRE(xt::all(xt::equal(restored.pindex, particle.pindex)));
    REQUIRE(xt::all(xt::equal(restored.pcount, particle.pcount)));
    REQUIRE(restored.xv.size() == particle.xv.size());
    REQUIRE(xt::all(xt::equal(restored.xv, 0.0)));
  };

  const int            address = 5;
  const int            end     = particle.pack(nullptr, address);
  std::vector<uint8_t> buffer(end);
  REQUIRE(particle.pack(buffer.data(), address) == end);

  const size_t num_bytes_xu = particle.xu.size() * sizeof(float64);
  const size_t num_bytes_index =
      (particle.gindex.size() + particle.pindex.size() + particle.pcount.size()) * sizeof(int32);
  REQUIRE(end - address > num_bytes_xu + num_bytes_index);
  REQUIRE(end - address < num_bytes_xu + num_bytes_index + 1000);

  {
    Particle restored;
    REQUIRE(restored.unpack(buffer.data(), address) == end);
    require_restored(restored);
  }

  SECTION("data of an older version")
  {
    // no format at the beginning, and the temporary array after the particles
    const auto           xu_end = buffer.end() - num_bytes_index;
    const auto*          xv     = reinterpret_cast<const uint8_t*>(particle.xv.data());
    std::vector<uint8_t> older(buffer.begin() + address + sizeof(int), xu_end);
    older.insert(older.end(), xv, xv + num_bytes_xu);
    older.insert(older.end(), xu_end, buffer.end());

    Particle restored;
    REQUIRE(restored.unpack(older.data(), 0) == static_cast<int>(older.size()));
    require_restored(restored);
  }

  SECTION("unknown format")
  {
    const int format = -2;
    std::memcpy(buffer.data() + address, &format, sizeof(int));
    Particle restored;
    REQUIRE_THROWS_AS(restored.unpack(buffer.data(), address), std::runtime_error);
  }
}
