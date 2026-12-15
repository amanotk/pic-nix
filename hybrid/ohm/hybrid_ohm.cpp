// -*- C++ -*-
#include "hybrid_ohm.hpp"

#include <cassert>
#include <iostream>

namespace hybrid
{
namespace
{
/// number of interior cells of a system
int count_cells(const engine::OhmSystemView& system)
{
  return (system.Ubz - system.Lbz + 1) * (system.Uby - system.Lby + 1) *
         (system.Ubx - system.Lbx + 1);
}

///
/// call operation(iz, iy, ix, jj) for each interior cell of the chunks of accessor, with jj the
/// position of the cell in the flat buffer (chunk-major, then z, y, x, as PicChunkAccessor)
///
template <typename Operation>
void for_each_cell(const HybridOhm::Accessor& accessor, Operation&& operation)
{
  const int csize = accessor.get_num_grids_per_chunk();
  for (int i = 0; i < accessor.get_num_chunks(); ++i) {
    const auto system = accessor.get_system(i);
    const int  nx     = system.Ubx - system.Lbx + 1;
    const int  ny     = system.Uby - system.Lby + 1;
    for (int iz = system.Lbz; iz <= system.Ubz; ++iz) {
      for (int iy = system.Lby; iy <= system.Uby; ++iy) {
        for (int ix = system.Lbx; ix <= system.Ubx; ++ix) {
          const int jz = iz - system.Lbz;
          const int jy = iy - system.Lby;
          const int jx = ix - system.Lbx;
          operation(system, iz, iy, ix, (jz * ny + jy) * nx + jx + i * csize);
        }
      }
    }
  }
}
} // namespace

void HybridOhm::Accessor::select_component(int component)
{
  assert(component >= 0 && component < 3);
  this->component = component;
}

void HybridOhm::Accessor::select_quantity(Quantity quantity)
{
  this->quantity = quantity;
}

void HybridOhm::Accessor::build_global_index(std::vector<int>& index, Dims3D dims) const
{
  assert(static_cast<int>(index.size()) >= get_num_grids_total());

  for_each_cell(*this, [&](const engine::OhmSystemView& system, int iz, int iy, int ix, int jj) {
    const int gz = system.offset[0] + iz - system.Lbz;
    const int gy = system.offset[1] + iy - system.Lby;
    const int gx = system.offset[2] + ix - system.Lbx;
    index[jj]    = flatten_index(gz, gy, gx, dims);
  });
}

int HybridOhm::Accessor::pack(float64* buffer, int size)
{
  assert(size >= get_num_grids_total());

  int count = 0;
  for_each_cell(*this, [&](const engine::OhmSystemView& system, int iz, int iy, int ix, int jj) {
    switch (quantity) {
    case Quantity::Source:
      buffer[jj] = system.source(iz, iy, ix, current_component::current_x + component);
      break;
    case Quantity::Charge:
      buffer[jj] = system.source(iz, iy, ix, current_component::charge);
      break;
    case Quantity::ElectricField:
      buffer[jj] = system.electric_field(iz, iy, ix, component);
      break;
    }
    ++count;
  });
  return count;
}

int HybridOhm::Accessor::unpack(float64* buffer, int size)
{
  assert(size >= get_num_grids_total());

  int count = 0;
  for_each_cell(*this, [&](const engine::OhmSystemView& system, int iz, int iy, int ix, int jj) {
    system.electric_field(iz, iy, ix, component) = buffer[jj];
    ++count;
  });
  return count;
}

int HybridOhm::Accessor::get_num_grids_per_chunk() const
{
  // every chunk has the same number of cells
  return get_num_chunks() > 0 ? count_cells(get_system(0)) : 0;
}

int HybridOhm::Accessor::get_num_grids_total() const
{
  return get_num_chunks() * get_num_grids_per_chunk();
}

HybridOhm::HybridOhm(const Dims3D& global_dims, const OhmCoefficients& coefficients,
                     const OhmSolverConfig& config)
    : global_dims(global_dims), coefficients(coefficients), config(config)
{
}

int HybridOhm::set_option(const nlohmann::json& config)
{
  static_cast<void>(config);
  return 0;
}

void HybridOhm::set_monitor(Monitor monitor)
{
  this->monitor = std::move(monitor);
}

const OhmSolveStats& HybridOhm::get_stats() const
{
  return stats;
}

const OhmSolverConfig& HybridOhm::get_config() const
{
  return config;
}

HybridOhm::Accessor* HybridOhm::as_ohm_accessor(elliptic::ChunkAccessor& accessor)
{
  auto* ohm_accessor = dynamic_cast<Accessor*>(&accessor);
  if (ohm_accessor == nullptr) {
    std::cerr << "HybridOhm requires a HybridOhm::Accessor" << std::endl;
  }
  return ohm_accessor;
}
} // namespace hybrid
