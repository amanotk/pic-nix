// -*- C++ -*-
#ifndef _HYBRID_OHM_HYBRID_OHM_CG_HPP_
#define _HYBRID_OHM_HYBRID_OHM_CG_HPP_

#include "hybrid_ohm.hpp"

#include <string>
#include <vector>

namespace hybrid
{
///
/// Preconditioned conjugate gradient for Ohm's law. The three components of the electric field
/// form one vector, so that the stopping criterion is the joint relative residual of GS. The
/// iteration starts from the electric field the chunks hold. It is the variant of Chronopoulos
/// and Gear, with a single global sum per iteration. The preconditioner
/// (OhmSolverConfig::preconditioner) is one of
///
/// - "block_gs": a forward and a backward Gauss-Seidel sweep over each chunk with zero ghost
///   cells (symmetric block Gauss-Seidel; it depends on the chunk decomposition);
/// - "gs": red, black and red Gauss-Seidel half-sweeps over the global red-black ordering,
///   with a halo exchange after the first two (independent of the decomposition; every direction
///   in use must have an even number of cells);
/// - "jacobi": the diagonal;
/// - "none".
///
/// The halo exchanges go through Accessor::exchange_electric(): a vector to exchange is copied
/// into the electric field components and back, as PicPoissonBasic does with phi.
///
class HybridOhmCg : public HybridOhm
{
public:
  /// the names of the preconditioners
  static const std::vector<std::string>& preconditioner_names();

  HybridOhmCg(const Dims3D& global_dims, const OhmCoefficients& coefficients,
              const OhmSolverConfig& config);

  int update_mapping(elliptic::ChunkAccessor& accessor) override;
  int copy_chunk_to_src(elliptic::ChunkAccessor& accessor) override;
  int copy_sol_to_chunk(elliptic::ChunkAccessor& accessor) override;
  int solve(elliptic::ChunkAccessor& accessor) override;

private:
  enum class Preconditioner { None, Jacobi, BlockGs, Gs };

  /// vectors of the iteration on a chunk, with the extents of its electric field array and three
  /// components
  struct ChunkWork {
    nix::Array4D<float64> x; ///< solution
    nix::Array4D<float64> r; ///< residual
    nix::Array4D<float64> z; ///< preconditioned residual
    nix::Array4D<float64> w; ///< operator applied to z
    nix::Array4D<float64> p; ///< search direction
    nix::Array4D<float64> s; ///< operator applied to p
    nix::Array4D<float64> g; ///< ghost cells of a zero electric field (boundary chunks only)
    bool                  has_boundary = false;
  };
  using Vector = nix::Array4D<float64> ChunkWork::*;

  Preconditioner         preconditioner;
  std::vector<ChunkWork> work;

  void allocate(const Accessor& accessor);
  /// the ghost cells that the domain boundary prescribes, into g; it overwrites the electric field
  void compute_boundary_value(Accessor& accessor);
  /// refresh the ghost cells of a vector. The boundary condition of the solution x may be
  /// inhomogeneous (a prescribed electric field); that of the residuals and directions is the
  /// same without the prescribed part, as homogeneous requests.
  void exchange(Accessor& accessor, Vector vector, bool homogeneous);
  void apply_operator(const Accessor& accessor, Vector source, Vector result);
  void apply_preconditioner(Accessor& accessor);
  /// the local parts of (r, z), (w, z) and (r, r) into products[0..2]
  void local_products(const Accessor& accessor, float64* products) const;
};
} // namespace hybrid

#endif
