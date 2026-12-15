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

/// the diagonal of the operator in a cell
float64 diagonal(const engine::OhmSystemView& system, const OhmCoefficients& coeff, int iz, int iy,
                 int ix)
{
  return system.source(iz, iy, ix, current_component::charge) + coeff.diagonal_minus_2_laplacian;
}

/// sum of the neighbors of a cell weighted with the Laplacian coefficients
float64 neighbor_sum(const nix::Array4D<float64>& v, const OhmCoefficients& coeff, int iz, int iy,
                     int ix, int c)
{
  return coeff.laplacian_x * (v(iz, iy, ix - 1, c) + v(iz, iy, ix + 1, c)) +
         coeff.laplacian_y * (v(iz, iy - 1, ix, c) + v(iz, iy + 1, ix, c)) +
         coeff.laplacian_z * (v(iz - 1, iy, ix, c) + v(iz + 1, iy, ix, c));
}

/// Gauss-Seidel update of z from r in a cell
void gauss_seidel(const engine::OhmSystemView& system, const OhmCoefficients& coeff,
                  const nix::Array4D<float64>& r, nix::Array4D<float64>& z, int iz, int iy, int ix)
{
  const float64 d = diagonal(system, coeff, iz, iy, ix);
  for (int c = 0; c < 3; ++c) {
    z(iz, iy, ix, c) = (r(iz, iy, ix, c) + neighbor_sum(z, coeff, iz, iy, ix, c)) / d;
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
  static const std::vector<std::string> names = {"ssor", "redblack", "jacobi", "none"};
  return names;
}

HybridOhmCg::HybridOhmCg(const Dims3D& global_dims, const OhmCoefficients& coefficients,
                         const OhmSolverConfig& config)
    : HybridOhm(global_dims, coefficients, config)
{
  const auto& name = config.preconditioner;
  if (name == "ssor") {
    preconditioner = Preconditioner::Ssor;
  } else if (name == "redblack") {
    preconditioner = Preconditioner::RedBlack;
  } else if (name == "jacobi") {
    preconditioner = Preconditioner::Jacobi;
  } else if (name == "none") {
    preconditioner = Preconditioner::None;
  } else {
    throw std::invalid_argument("Hybrid ohm_preconditioner \"" + name +
                                "\" is unknown (available: \"ssor\", \"redblack\", \"jacobi\", "
                                "\"none\")");
  }

  // the red-black coloring must be consistent across the periodic boundaries
  if (preconditioner == Preconditioner::RedBlack) {
    const float64 laplacian[3] = {coefficients.laplacian_z, coefficients.laplacian_y,
                                  coefficients.laplacian_x};
    for (int dir = 0; dir < 3; ++dir) {
      if (laplacian[dir] != 0 && global_dims[dir] % 2 != 0) {
        throw std::invalid_argument("Hybrid ohm_preconditioner \"redblack\" requires an even "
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
    for (auto vector :
         {&ChunkWork::x, &ChunkWork::r, &ChunkWork::z, &ChunkWork::p, &ChunkWork::ap}) {
      auto& v = work[i].*vector;
      if (v.shape(0) != shape[0] || v.shape(1) != shape[1] || v.shape(2) != shape[2]) {
        v.resize({shape[0], shape[1], shape[2], 3});
        v.fill(0);
      }
    }
  }
}

void HybridOhmCg::exchange(Accessor& accessor, Vector vector)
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

  // the first layer of ghost cells, which the stencil reads
  for (int i = 0; i < num_chunks; ++i) {
    const auto system = accessor.get_system(i);
    auto&      v      = work[i].*vector;
    auto&      e      = system.electric_field;
    const auto copy   = [&](int iz, int iy, int ix) {
      for (int c = 0; c < 3; ++c) {
        v(iz, iy, ix, c) = e(iz, iy, ix, c);
      }
    };
    for (int iz = system.Lbz - 1; iz <= system.Ubz + 1; ++iz) {
      for (int iy = system.Lby - 1; iy <= system.Uby + 1; ++iy) {
        const bool inner =
            iz >= system.Lbz && iz <= system.Ubz && iy >= system.Lby && iy <= system.Uby;
        if (inner) {
          copy(iz, iy, system.Lbx - 1);
          copy(iz, iy, system.Ubx + 1);
        } else {
          for (int ix = system.Lbx - 1; ix <= system.Ubx + 1; ++ix) {
            copy(iz, iy, ix);
          }
        }
      }
    }
  }
}

void HybridOhmCg::apply_operator(const Accessor& accessor, Vector source, Vector result)
{
  for (int i = 0; i < accessor.get_num_chunks(); ++i) {
    const auto  system = accessor.get_system(i);
    const auto& v      = work[i].*source;
    auto&       av     = work[i].*result;
    for_each_interior(system, [&](int iz, int iy, int ix) {
      const float64 d = diagonal(system, coefficients, iz, iy, ix);
      for (int c = 0; c < 3; ++c) {
        av(iz, iy, ix, c) = d * v(iz, iy, ix, c) - neighbor_sum(v, coefficients, iz, iy, ix, c);
      }
    });
  }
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

  if (preconditioner == Preconditioner::Ssor) {
    // forward and backward Gauss-Seidel sweeps from zero within each chunk, with zero ghost
    // cells: symmetric block SSOR
    for (int i = 0; i < num_chunks; ++i) {
      const auto system = accessor.get_system(i);
      auto&      w      = work[i];
      w.z.fill(0);
      for_each_interior(system, [&](int iz, int iy, int ix) {
        gauss_seidel(system, coefficients, w.r, w.z, iz, iy, ix);
      });
      for_each_interior_reverse(system, [&](int iz, int iy, int ix) {
        gauss_seidel(system, coefficients, w.r, w.z, iz, iy, ix);
      });
    }
    return;
  }

  // red, black, red: symmetric Gauss-Seidel from zero in the red-black ordering (a second black
  // half-sweep would repeat the first). The first red half-sweep sees zero black neighbors, and
  // each later half-sweep reads only cells of the other color, so z needs no zero fill.
  const auto half_sweep = [&](int target, bool first) {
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
              gauss_seidel(system, coefficients, w.r, w.z, iz, iy, ix);
            }
          }
        }
      }
    }
  };
  half_sweep(0, true);
  exchange(accessor, &ChunkWork::z);
  half_sweep(1, false);
  exchange(accessor, &ChunkWork::z);
  half_sweep(0, false);
}

std::pair<float64, float64> HybridOhmCg::local_dots(const Accessor& accessor, Vector a, Vector b,
                                                    Vector c, Vector d) const
{
  float64 ab = 0;
  float64 cd = 0;
  for (int i = 0; i < accessor.get_num_chunks(); ++i) {
    const auto  system = accessor.get_system(i);
    const auto& w      = work[i];
    for_each_interior(system, [&](int iz, int iy, int ix) {
      for (int k = 0; k < 3; ++k) {
        ab += (w.*a)(iz, iy, ix, k) * (w.*b)(iz, iy, ix, k);
        cd += (w.*c)(iz, iy, ix, k) * (w.*d)(iz, iy, ix, k);
      }
    });
  }
  return {ab, cd};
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

  // apply operation(w, iz, iy, ix) to the interior cells of every chunk
  const auto for_each_cell = [&](auto&& operation) {
    for (int i = 0; i < num_chunks; ++i) {
      const auto system = systems.get_system(i);
      auto&      w      = work[i];
      for_each_interior(system, [&](int iz, int iy, int ix) { operation(system, w, iz, iy, ix); });
    }
  };

  // initial guess from the electric field (with fresh ghost cells), its residual and the norm of
  // the right-hand side
  stats = {};
  for_each_cell([&](const engine::OhmSystemView& system, ChunkWork& w, int iz, int iy, int ix) {
    for (int c = 0; c < 3; ++c) {
      w.x(iz, iy, ix, c) = system.electric_field(iz, iy, ix, c);
    }
  });
  exchange(systems, &ChunkWork::x);
  apply_operator(systems, &ChunkWork::x, &ChunkWork::ap);
  float64 local_rr = 0;
  float64 local_bb = 0;
  for_each_cell([&](const engine::OhmSystemView& system, ChunkWork& w, int iz, int iy, int ix) {
    for (int c = 0; c < 3; ++c) {
      const float64 b    = system.source(iz, iy, ix, current_component::current_x + c);
      const float64 r    = b - w.ap(iz, iy, ix, c);
      w.r(iz, iy, ix, c) = r;
      local_rr += r * r;
      local_bb += b * b;
    }
  });
  const auto [rr0, bb] = systems.allreduce_sum(local_rr, local_bb);
  update_stats(0, rr0, bb);

  if (!stats.converged) {
    apply_preconditioner(systems);
    for_each_cell([&](const engine::OhmSystemView&, ChunkWork& w, int iz, int iy, int ix) {
      for (int c = 0; c < 3; ++c) {
        w.p(iz, iy, ix, c) = w.z(iz, iy, ix, c);
      }
    });
    float64 rz = systems
                     .allreduce_sum(local_dots(systems, &ChunkWork::r, &ChunkWork::z, &ChunkWork::r,
                                               &ChunkWork::z)
                                        .first,
                                    0)
                     .first;

    for (int iteration = 1; iteration <= config.max_iterations; ++iteration) {
      exchange(systems, &ChunkWork::p);
      apply_operator(systems, &ChunkWork::p, &ChunkWork::ap);
      const float64 pap = systems
                              .allreduce_sum(local_dots(systems, &ChunkWork::p, &ChunkWork::ap,
                                                        &ChunkWork::p, &ChunkWork::ap)
                                                 .first,
                                             0)
                              .first;
      const float64 alpha = rz / pap;
      for_each_cell([&](const engine::OhmSystemView&, ChunkWork& w, int iz, int iy, int ix) {
        for (int c = 0; c < 3; ++c) {
          w.x(iz, iy, ix, c) += alpha * w.p(iz, iy, ix, c);
          w.r(iz, iy, ix, c) -= alpha * w.ap(iz, iy, ix, c);
        }
      });

      apply_preconditioner(systems);
      const auto [local_rz, local_rr] =
          local_dots(systems, &ChunkWork::r, &ChunkWork::z, &ChunkWork::r, &ChunkWork::r);
      const auto [rz_new, rr] = systems.allreduce_sum(local_rz, local_rr);
      update_stats(iteration, rr, bb);
      if (monitor) {
        monitor(iteration, stats);
      }
      if (stats.converged) {
        break;
      }

      const float64 beta = rz_new / rz;
      rz                 = rz_new;
      for_each_cell([&](const engine::OhmSystemView&, ChunkWork& w, int iz, int iy, int ix) {
        for (int c = 0; c < 3; ++c) {
          w.p(iz, iy, ix, c) = w.z(iz, iy, ix, c) + beta * w.p(iz, iy, ix, c);
        }
      });
    }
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
