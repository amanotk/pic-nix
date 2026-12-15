// -*- C++ -*-
#ifndef _HYBRID_OHM_HYBRID_OHM_PETSC_HPP_
#define _HYBRID_OHM_HYBRID_OHM_PETSC_HPP_

#include "hybrid_ohm.hpp"

#include <memory>

namespace hybrid
{
///
/// Ohm's law through PETSc (the counterpart of PicPoissonPetsc), on a periodic DMDA of the global
/// grid. The off-diagonal part of the matrix is the constant Laplacian; each solve sets the
/// diagonal q + 2 sum_d k_d, so that the preconditioner is set up once per solve, and solves for
/// the three components of the electric field in turn, starting from the field the chunks hold.
///
/// The KSP stops a component when its residual falls below tolerance * |S| / sqrt(3), with |S|
/// the norm of the right-hand side of all three components: the joint relative residual of the
/// other solvers then lies below the tolerance. The tolerances therefore come from
/// OhmSolverConfig, not from the PETSc options. The other options come from set_option()
/// (`[parameter.ohm_petsc]`) or the PETSC_OPTIONS environment variable; unless they name others,
/// -ksp_type cg -ksp_norm_type unpreconditioned -pc_type gamg apply.
///
/// GAMG reuses its interpolation from the earlier set-ups, so that a restart reproduces the
/// uninterrupted run only to the solver tolerance; the chunk layout (a rebalance) does not change
/// the result.
///
class HybridOhmPetsc : public HybridOhm
{
public:
  HybridOhmPetsc(const Dims3D& global_dims, const OhmCoefficients& coefficients,
                 const OhmSolverConfig& config);

  ~HybridOhmPetsc() override;

  int update_mapping(elliptic::ChunkAccessor& accessor) override;
  int copy_chunk_to_src(elliptic::ChunkAccessor& accessor) override;
  int copy_sol_to_chunk(elliptic::ChunkAccessor& accessor) override;
  int set_option(const nlohmann::json& config) override;
  int solve(elliptic::ChunkAccessor& accessor) override;

private:
  class Impl;
  std::unique_ptr<Impl> impl;
};
} // namespace hybrid

#endif
