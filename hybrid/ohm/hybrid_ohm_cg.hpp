// -*- C++ -*-
#ifndef _HYBRID_OHM_HYBRID_OHM_CG_HPP_
#define _HYBRID_OHM_HYBRID_OHM_CG_HPP_

#include "hybrid_ohm.hpp"

#include <string>
#include <utility>
#include <vector>

namespace hybrid
{
///
/// Preconditioned conjugate gradient for Ohm's law. The three components of the electric field
/// form one vector, so that the stopping criterion is the joint relative residual of SSOR2. The
/// iteration starts from the electric field the chunks hold. The preconditioner
/// (OhmSolverConfig::preconditioner) is one of
///
/// - "ssor": a forward and a backward Gauss-Seidel sweep over each chunk with zero ghost cells
///   (block SSOR; it depends on the chunk decomposition);
/// - "redblack": red, black and red Gauss-Seidel half-sweeps over the global red-black ordering,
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
  enum class Preconditioner { None, Jacobi, Ssor, RedBlack };

  /// vectors of the iteration on a chunk, with the extents of its electric field array and three
  /// components
  struct ChunkWork {
    nix::Array4D<float64> x;  ///< solution
    nix::Array4D<float64> r;  ///< residual
    nix::Array4D<float64> z;  ///< preconditioned residual
    nix::Array4D<float64> p;  ///< search direction
    nix::Array4D<float64> ap; ///< operator applied to p
  };
  using Vector = nix::Array4D<float64> ChunkWork::*;

  Preconditioner         preconditioner;
  std::vector<ChunkWork> work;

  void allocate(const Accessor& accessor);
  void exchange(Accessor& accessor, Vector vector);
  void apply_operator(const Accessor& accessor, Vector source, Vector result);
  void apply_preconditioner(Accessor& accessor);
  /// local dot products a . b and c . d
  std::pair<float64, float64> local_dots(const Accessor& accessor, Vector a, Vector b, Vector c,
                                         Vector d) const;
};
} // namespace hybrid

#endif
