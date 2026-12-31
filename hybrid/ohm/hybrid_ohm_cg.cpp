// -*- C++ -*-
#include "hybrid_ohm_cg.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hybrid
{
namespace
{
/// call operation(iz, iy, ix) for each interior cell of system, in increasing order
template <typename Operation>
void for_each_interior(const engine::OhmSystemView& system, Operation&& operation)
{
  for (int iz = system.Lbz; iz <= system.Ubz; ++iz) {
    for (int iy = system.Lby; iy <= system.Uby; ++iy) {
      for (int ix = system.Lbx; ix <= system.Ubx; ++ix) {
        operation(iz, iy, ix);
      }
    }
  }
}

/// call operation(iz, iy, ix) for each interior cell of system, in decreasing order
template <typename Operation>
void for_each_interior_reverse(const engine::OhmSystemView& system, Operation&& operation)
{
  for (int iz = system.Ubz; iz >= system.Lbz; --iz) {
    for (int iy = system.Uby; iy >= system.Lby; --iy) {
      for (int ix = system.Ubx; ix >= system.Lbx; --ix) {
        operation(iz, iy, ix);
      }
    }
  }
}

/// call operation(iz, iy, ix) for each interior cell of system and its first layer of ghost cells
/// along the dimensions with extent
template <typename Operation>
void for_each_with_ghost(const engine::OhmSystemView& system, const OhmCoefficients& coeff,
                         Operation&& operation)
{
  const int sz = coeff.laplacian_z != 0 ? 1 : 0;
  const int sy = coeff.laplacian_y != 0 ? 1 : 0;
  const int sx = coeff.laplacian_x != 0 ? 1 : 0;
  for (int iz = system.Lbz - sz; iz <= system.Ubz + sz; ++iz) {
    for (int iy = system.Lby - sy; iy <= system.Uby + sy; ++iy) {
      for (int ix = system.Lbx - sx; ix <= system.Ubx + sx; ++ix) {
        operation(iz, iy, ix);
      }
    }
  }
}

/// call operation(iz, iy, ix) for each ghost cell next to a face of system, along the dimensions
/// with extent: those that the stencil reads
template <typename Operation>
void for_each_face_ghost(const engine::OhmSystemView& system, const OhmCoefficients& coeff,
                         Operation&& operation)
{
  if (coeff.laplacian_z != 0) {
    for (int iz : {system.Lbz - 1, system.Ubz + 1}) {
      for (int iy = system.Lby; iy <= system.Uby; ++iy) {
        for (int ix = system.Lbx; ix <= system.Ubx; ++ix) {
          operation(iz, iy, ix);
        }
      }
    }
  }
  if (coeff.laplacian_y != 0) {
    for (int iz = system.Lbz; iz <= system.Ubz; ++iz) {
      for (int iy : {system.Lby - 1, system.Uby + 1}) {
        for (int ix = system.Lbx; ix <= system.Ubx; ++ix) {
          operation(iz, iy, ix);
        }
      }
    }
  }
  if (coeff.laplacian_x != 0) {
    for (int iz = system.Lbz; iz <= system.Ubz; ++iz) {
      for (int iy = system.Lby; iy <= system.Uby; ++iy) {
        for (int ix : {system.Lbx - 1, system.Ubx + 1}) {
          operation(iz, iy, ix);
        }
      }
    }
  }
}

/// the diagonal of the operator in a cell
float64 diagonal(const engine::OhmSystemView& system, const OhmCoefficients& coeff, int iz, int iy,
                 int ix)
{
  return system.source(iz, iy, ix, current_component::charge) + coeff.diagonal_minus_2_laplacian;
}

/// Gauss-Seidel update of z from r in a cell
template <typename NeighborSum>
void gauss_seidel(const engine::OhmSystemView& system, const OhmCoefficients& coeff,
                  const NeighborSum& neighbor_sum, const nix::Array4D<float64>& r,
                  nix::Array4D<float64>& z, int iz, int iy, int ix)
{
  const float64 d = diagonal(system, coeff, iz, iy, ix);
  for (int c = 0; c < 3; ++c) {
    z(iz, iy, ix, c) = (r(iz, iy, ix, c) + neighbor_sum(z, iz, iy, ix, c)) / d;
  }
}

/// color of a cell in the global red-black ordering (0: red, 1: black)
int color(const engine::OhmSystemView& system, int iz, int iy, int ix)
{
  return (system.offset[0] + iz - system.Lbz + system.offset[1] + iy - system.Lby +
          system.offset[2] + ix - system.Lbx) &
         1;
}
} // namespace

const std::vector<std::string>& HybridOhmCg::preconditioner_names()
{
  static const std::vector<std::string> names = {"jacobi", "gs", "block_gs", "none"};
  return names;
}

HybridOhmCg::HybridOhmCg(const Dims3D& global_dims, const OhmCoefficients& coefficients,
                         const OhmSolverConfig& config)
    : HybridOhm(global_dims, coefficients, config)
{
  const auto& name = config.preconditioner;
  if (name == "block_gs") {
    preconditioner = Preconditioner::BlockGs;
  } else if (name == "gs") {
    preconditioner = Preconditioner::Gs;
  } else if (name == "jacobi") {
    preconditioner = Preconditioner::Jacobi;
  } else if (name == "none") {
    preconditioner = Preconditioner::None;
  } else {
    throw std::invalid_argument("Hybrid ohm_preconditioner \"" + name +
                                "\" is unknown (available: \"jacobi\", \"gs\", \"block_gs\", "
                                "\"none\")");
  }

  // the red-black coloring must be consistent across the periodic boundaries
  if (preconditioner == Preconditioner::Gs) {
    const float64 laplacian[3] = {coefficients.laplacian_z, coefficients.laplacian_y,
                                  coefficients.laplacian_x};
    for (int dir = 0; dir < 3; ++dir) {
      if (laplacian[dir] != 0 && global_dims[dir] % 2 != 0) {
        throw std::invalid_argument("Hybrid ohm_preconditioner \"gs\" requires an even "
                                    "number of cells along every direction in use");
      }
    }
  }
}

int HybridOhmCg::update_mapping(elliptic::ChunkAccessor& accessor)
{
  static_cast<void>(accessor);
  return 0;
}

int HybridOhmCg::copy_chunk_to_src(elliptic::ChunkAccessor& accessor)
{
  // the iteration reads the chunk arrays directly
  return accessor.get_num_grids_total();
}

int HybridOhmCg::copy_sol_to_chunk(elliptic::ChunkAccessor& accessor)
{
  return accessor.get_num_grids_total();
}

void HybridOhmCg::allocate(const Accessor& accessor)
{
  // zero only new arrays: every value read is written first, and the ghost cells must stay finite
  work.resize(accessor.get_num_chunks());
  for (int i = 0; i < accessor.get_num_chunks(); ++i) {
    const auto& shape = accessor.get_system(i).electric_field.shape();
    for (auto vector : {&ChunkWork::x, &ChunkWork::r, &ChunkWork::z, &ChunkWork::w, &ChunkWork::p,
                        &ChunkWork::s, &ChunkWork::g}) {
      auto& v = work[i].*vector;
      if (v.shape(0) != shape[0] || v.shape(1) != shape[1] || v.shape(2) != shape[2]) {
        v.resize({shape[0], shape[1], shape[2], 3});
        v.fill(0);
      }
    }
  }
}

void HybridOhmCg::compute_boundary_value(Accessor& accessor)
{
  for (int i = 0; i < accessor.get_num_chunks(); ++i) {
    auto& w        = work[i];
    w.has_boundary = accessor.has_boundary(i);
    if (!w.has_boundary) {
      continue;
    }
    const auto system = accessor.get_system(i);
    auto&      e      = system.electric_field;
    for_each_with_ghost(system, coefficients, [&](int iz, int iy, int ix) {
      for (int c = 0; c < 3; ++c) {
        e(iz, iy, ix, c) = 0;
      }
    });
    accessor.set_boundary_electric(i);
    for_each_with_ghost(system, coefficients, [&](int iz, int iy, int ix) {
      for (int c = 0; c < 3; ++c) {
        w.g(iz, iy, ix, c) = e(iz, iy, ix, c);
      }
    });
  }
}

void HybridOhmCg::exchange(Accessor& accessor, Vector vector, bool homogeneous)
{
  const int num_chunks = accessor.get_num_chunks();
  for (int i = 0; i < num_chunks; ++i) {
    const auto system = accessor.get_system(i);
    auto&      v      = work[i].*vector;
    for_each_interior(system, [&](int iz, int iy, int ix) {
      for (int c = 0; c < 3; ++c) {
        system.electric_field(iz, iy, ix, c) = v(iz, iy, ix, c);
      }
    });
  }
  accessor.exchange_electric();

  for (int i = 0; i < num_chunks; ++i) {
    const auto system   = accessor.get_system(i);
    auto&      v        = work[i].*vector;
    auto&      e        = system.electric_field;
    const bool subtract = homogeneous && work[i].has_boundary;
    for_each_face_ghost(system, coefficients, [&](int iz, int iy, int ix) {
      for (int c = 0; c < 3; ++c) {
        v(iz, iy, ix, c) = e(iz, iy, ix, c);
        if (subtract) {
          v(iz, iy, ix, c) -= work[i].g(iz, iy, ix, c);
        }
      }
    });
  }
}

void HybridOhmCg::apply_operator(const Accessor& accessor, Vector source, Vector result)
{
  dispatch_neighbor_sum(coefficients, [&](const auto& neighbor_sum) {
    for (int i = 0; i < accessor.get_num_chunks(); ++i) {
      const auto  system = accessor.get_system(i);
      const auto& v      = work[i].*source;
      auto&       av     = work[i].*result;
      for_each_interior(system, [&](int iz, int iy, int ix) {
        const float64 d = diagonal(system, coefficients, iz, iy, ix);
        for (int c = 0; c < 3; ++c) {
          av(iz, iy, ix, c) = d * v(iz, iy, ix, c) - neighbor_sum(v, iz, iy, ix, c);
        }
      });
    }
  });
}

void HybridOhmCg::apply_preconditioner(Accessor& accessor)
{
  const int num_chunks = accessor.get_num_chunks();

  if (preconditioner == Preconditioner::None || preconditioner == Preconditioner::Jacobi) {
    const bool scale = preconditioner == Preconditioner::Jacobi;
    for (int i = 0; i < num_chunks; ++i) {
      const auto system = accessor.get_system(i);
      auto&      w      = work[i];
      for_each_interior(system, [&](int iz, int iy, int ix) {
        const float64 d = scale ? diagonal(system, coefficients, iz, iy, ix) : 1.0;
        for (int c = 0; c < 3; ++c) {
          w.z(iz, iy, ix, c) = w.r(iz, iy, ix, c) / d;
        }
      });
    }
    return;
  }

  if (preconditioner == Preconditioner::BlockGs) {
    // forward and backward Gauss-Seidel sweeps from zero within each chunk, with zero ghost
    // cells: symmetric block Gauss-Seidel
    dispatch_neighbor_sum(coefficients, [&](const auto& neighbor_sum) {
      for (int i = 0; i < num_chunks; ++i) {
        const auto system = accessor.get_system(i);
        auto&      w      = work[i];
        w.z.fill(0);
        for_each_interior(system, [&](int iz, int iy, int ix) {
          gauss_seidel(system, coefficients, neighbor_sum, w.r, w.z, iz, iy, ix);
        });
        for_each_interior_reverse(system, [&](int iz, int iy, int ix) {
          gauss_seidel(system, coefficients, neighbor_sum, w.r, w.z, iz, iy, ix);
        });
      }
    });
    return;
  }

  // red, black, red: symmetric Gauss-Seidel from zero in the red-black ordering (a second black
  // half-sweep would repeat the first). The zero fill is for the walls: a ghost cell there mirrors
  // the black cell next to it, which the black half-sweep would otherwise read from the last call.
  for (int i = 0; i < num_chunks; ++i) {
    work[i].z.fill(0);
  }
  const auto half_sweep = [&](int target, bool first) {
    dispatch_neighbor_sum(coefficients, [&](const auto& neighbor_sum) {
      for (int i = 0; i < num_chunks; ++i) {
        const auto system = accessor.get_system(i);
        auto&      w      = work[i];
        for (int iz = system.Lbz; iz <= system.Ubz; ++iz) {
          for (int iy = system.Lby; iy <= system.Uby; ++iy) {
            const int start = system.Lbx + ((color(system, iz, iy, system.Lbx) + target) & 1);
            for (int ix = start; ix <= system.Ubx; ix += 2) {
              if (first) {
                const float64 d = diagonal(system, coefficients, iz, iy, ix);
                for (int c = 0; c < 3; ++c) {
                  w.z(iz, iy, ix, c) = w.r(iz, iy, ix, c) / d;
                }
              } else {
                gauss_seidel(system, coefficients, neighbor_sum, w.r, w.z, iz, iy, ix);
              }
            }
          }
        }
      }
    });
  };
  half_sweep(0, true);
  exchange(accessor, &ChunkWork::z, true);
  half_sweep(1, false);
  exchange(accessor, &ChunkWork::z, true);
  half_sweep(0, false);
}

void HybridOhmCg::local_products(const Accessor& accessor, float64* products) const
{
  float64 rz = 0;
  float64 wz = 0;
  float64 rr = 0;
  for (int i = 0; i < accessor.get_num_chunks(); ++i) {
    const auto  system = accessor.get_system(i);
    const auto& w      = work[i];
    for_each_interior(system, [&](int iz, int iy, int ix) {
      for (int c = 0; c < 3; ++c) {
        const float64 r = w.r(iz, iy, ix, c);
        const float64 z = w.z(iz, iy, ix, c);
        rz += r * z;
        wz += w.w(iz, iy, ix, c) * z;
        rr += r * r;
      }
    });
  }
  products[0] = rz;
  products[1] = wz;
  products[2] = rr;
}

int HybridOhmCg::solve(elliptic::ChunkAccessor& accessor)
{
  auto* ohm_accessor = as_ohm_accessor(accessor);
  if (ohm_accessor == nullptr) {
    return 1;
  }
  auto&     systems    = *ohm_accessor;
  const int num_chunks = systems.get_num_chunks();
  allocate(systems);

  const auto update_stats = [&](int iteration, float64 rr, float64 bb) {
    stats.iterations        = iteration;
    stats.residual_norm     = std::sqrt(rr);
    stats.source_norm       = std::sqrt(bb);
    stats.relative_residual = stats.residual_norm / (stats.source_norm + 1.0e-32);
    if (!std::isfinite(stats.relative_residual)) {
      throw std::runtime_error("Hybrid CG produced a non-finite residual");
    }
    stats.converged = stats.relative_residual < config.tolerance;
  };

  // apply operation(system, w, iz, iy, ix) to the interior cells of every chunk
  const auto for_each_cell = [&](auto&& operation) {
    for (int i = 0; i < num_chunks; ++i) {
      const auto system = systems.get_system(i);
      auto&      w      = work[i];
      for_each_interior(system, [&](int iz, int iy, int ix) { operation(system, w, iz, iy, ix); });
    }
  };

  // z = M^-1 r and w = A z
  const auto precondition = [&]() {
    apply_preconditioner(systems);
    exchange(systems, &ChunkWork::z, true);
    apply_operator(systems, &ChunkWork::z, &ChunkWork::w);
  };

  // The CG iteration of Chronopoulos and Gear (1989): s = A p follows from w = A z by the same
  // recurrence as p from z, so that the three inner products of an iteration, (r, z), (w, z) and
  // (r, r), go into a single global sum.

  // initial guess from the electric field (with fresh ghost cells), its residual and the norm of
  // the right-hand side
  stats = {};
  for_each_cell([&](const engine::OhmSystemView& system, ChunkWork& w, int iz, int iy, int ix) {
    for (int c = 0; c < 3; ++c) {
      w.x(iz, iy, ix, c) = system.electric_field(iz, iy, ix, c);
    }
  });
  compute_boundary_value(systems);
  exchange(systems, &ChunkWork::x, false);
  apply_operator(systems, &ChunkWork::x, &ChunkWork::w);
  float64 local_bb = 0;
  for_each_cell([&](const engine::OhmSystemView& system, ChunkWork& w, int iz, int iy, int ix) {
    for (int c = 0; c < 3; ++c) {
      const float64 b    = system.source(iz, iy, ix, current_component::current_x + c);
      w.r(iz, iy, ix, c) = b - w.w(iz, iy, ix, c);
      local_bb += b * b;
    }
  });
  precondition();
  float64 sums[4];
  local_products(systems, sums);
  sums[3] = local_bb;
  systems.allreduce_sum(sums, 4);
  const float64 bb = sums[3];
  update_stats(0, sums[2], bb);

  // the first direction is z itself: beta = 0, and p = s = 0 for the recurrences
  for_each_cell([&](const engine::OhmSystemView&, ChunkWork& w, int iz, int iy, int ix) {
    for (int c = 0; c < 3; ++c) {
      w.p(iz, iy, ix, c) = 0;
      w.s(iz, iy, ix, c) = 0;
    }
  });
  float64 gamma = sums[0];
  float64 alpha = gamma / sums[1];
  float64 beta  = 0;
  for (int iteration = 1; !stats.converged && iteration <= config.max_iterations; ++iteration) {
    for_each_cell([&](const engine::OhmSystemView&, ChunkWork& w, int iz, int iy, int ix) {
      for (int c = 0; c < 3; ++c) {
        const float64 p    = w.z(iz, iy, ix, c) + beta * w.p(iz, iy, ix, c);
        const float64 s    = w.w(iz, iy, ix, c) + beta * w.s(iz, iy, ix, c);
        w.p(iz, iy, ix, c) = p;
        w.s(iz, iy, ix, c) = s;
        w.x(iz, iy, ix, c) += alpha * p;
        w.r(iz, iy, ix, c) -= alpha * s;
      }
    });

    precondition();
    local_products(systems, sums);
    systems.allreduce_sum(sums, 3);
    update_stats(iteration, sums[2], bb);
    if (monitor) {
      monitor(iteration, stats);
    }

    const float64 gamma_new = sums[0];
    beta                    = gamma_new / gamma;
    alpha                   = gamma_new / (sums[1] - beta * gamma_new / alpha);
    gamma                   = gamma_new;
  }

  // the solution into the electric field (its ghost cells are left to the caller)
  for_each_cell([&](const engine::OhmSystemView& system, ChunkWork& w, int iz, int iy, int ix) {
    for (int c = 0; c < 3; ++c) {
      system.electric_field(iz, iy, ix, c) = w.x(iz, iy, ix, c);
    }
  });
  return 0;
}
} // namespace hybrid
