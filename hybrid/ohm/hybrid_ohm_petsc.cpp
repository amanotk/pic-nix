// -*- C++ -*-
#include "hybrid_ohm_petsc.hpp"

#include "elliptic/petsc_interface.hpp"
#include "elliptic/petsc_matrix_helpers.hpp"

#include <petscdmda.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace hybrid
{
namespace
{
/// throw for a PETSc error
void check(PetscErrorCode ierr, const char* what)
{
  if (ierr != 0) {
    throw std::runtime_error(std::string("Hybrid PETSc Ohm's law solver: ") + what +
                             " failed with error code " + std::to_string(ierr));
  }
}

/// set a PETSc option unless it is already set (e.g. on the command line)
void set_default_option(const char* name, const char* value)
{
  PetscBool set = PETSC_FALSE;
  check(PetscOptionsHasName(nullptr, nullptr, name, &set), "PetscOptionsHasName");
  if (!set) {
    check(PetscOptionsSetValue(nullptr, name, value), "PetscOptionsSetValue");
  }
}

/// state of a component solve for the KSP monitor
struct MonitorContext {
  const HybridOhm::Monitor* monitor;
  float64                   source_norm;
};

PetscErrorCode monitor_component(KSP, PetscInt iteration, PetscReal residual_norm, void* context)
{
  const auto*   ctx = static_cast<MonitorContext*>(context);
  OhmSolveStats stats;
  stats.iterations        = static_cast<int>(iteration);
  stats.residual_norm     = residual_norm;
  stats.source_norm       = ctx->source_norm;
  stats.relative_residual = residual_norm / (ctx->source_norm + 1.0e-32);
  (*ctx->monitor)(stats.iterations, stats);
  return 0;
}
} // namespace

class HybridOhmPetsc::Impl : public elliptic::PetscInterface
{
public:
  Impl(const Dims3D& dims, const OhmCoefficients& coefficients)
      : PetscInterface(dims), coefficients(coefficients)
  {
    set_default_option("-ksp_type", "cg");
    set_default_option("-ksp_norm_type", "unpreconditioned");
    set_default_option("-pc_type", "gamg");
    setup();
    if (dm_obj == nullptr) {
      throw std::invalid_argument("Hybrid ohm_solver = \"petsc\" does not support the grid "
                                  "(the dimensions in use must be x, x-y or x-y-z)");
    }
    check(KSPSetInitialGuessNonzero(ksp_obj, PETSC_TRUE), "KSPSetInitialGuessNonzero");
    for (auto vectors : {&rhs, &sol}) {
      for (auto& vector : *vectors) {
        check(VecDuplicate(vector_src_g, &vector), "VecDuplicate");
      }
    }
    check(VecDuplicate(vector_src_g, &work), "VecDuplicate");
  }

  ~Impl() override
  {
    for (auto vectors : {&rhs, &sol}) {
      for (auto& vector : *vectors) {
        if (vector != nullptr) {
          VecDestroy(&vector);
        }
      }
    }
    if (work != nullptr) {
      VecDestroy(&work);
    }
  }

  /// rebuild the scatter between the chunks and the DMDA only when the cells of a rank change
  /// (after a rebalance): every rank must agree, since the rebuild is collective
  int update_mapping(elliptic::ChunkAccessor& accessor) override
  {
    std::vector<int> index(accessor.get_num_grids_total());
    accessor.build_global_index(index, dims);
    int changed = index != mapped_index ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_LOR, PETSC_COMM_WORLD);
    if (changed == 0) {
      return 0;
    }
    mapped_index = std::move(index);
    return PetscInterface::update_mapping(accessor);
  }

  /// not used: HybridOhmPetsc::solve() calls run()
  int solve(elliptic::ChunkAccessor&) override
  {
    return 1;
  }

  void run(Accessor& accessor, const OhmSolverConfig& config, const Monitor& monitor,
           OhmSolveStats& stats)
  {
    using Quantity = Accessor::Quantity;

    // the diagonal q + 2 sum_d k_d of this solve
    accessor.select_quantity(Quantity::Charge);
    gather(accessor, work);
    check(VecShift(work, coefficients.diagonal_minus_2_laplacian), "VecShift");
    check(MatDiagonalSet(matrix, work, INSERT_VALUES), "MatDiagonalSet");
    check(KSPSetOperators(ksp_obj, matrix, matrix), "KSPSetOperators");

    // the right-hand sides, their joint norm, and the initial guesses
    float64 bb = 0;
    for (int c = 0; c < 3; ++c) {
      accessor.select_component(c);
      accessor.select_quantity(Quantity::Source);
      gather(accessor, rhs[c]);
      PetscReal norm = 0;
      check(VecNorm(rhs[c], NORM_2, &norm), "VecNorm");
      bb += norm * norm;
      accessor.select_quantity(Quantity::ElectricField);
      gather(accessor, sol[c]);
    }
    accessor.select_quantity(Quantity::Source);
    const float64 source_norm = std::sqrt(bb);
    check(KSPSetTolerances(ksp_obj, 0.0, config.tolerance * source_norm / std::sqrt(3.0),
                           PETSC_DEFAULT, config.max_iterations),
          "KSPSetTolerances");

    MonitorContext context{&monitor, source_norm};
    check(KSPMonitorCancel(ksp_obj), "KSPMonitorCancel");
    if (monitor) {
      check(KSPMonitorSet(ksp_obj, monitor_component, &context, nullptr), "KSPMonitorSet");
    }

    int  iterations = 0;
    bool converged  = true;
    for (int c = 0; c < 3; ++c) {
      check(KSPSolve(ksp_obj, rhs[c], sol[c]), "KSPSolve");
      PetscInt           count  = 0;
      KSPConvergedReason reason = KSP_CONVERGED_ITERATING;
      check(KSPGetIterationNumber(ksp_obj, &count), "KSPGetIterationNumber");
      check(KSPGetConvergedReason(ksp_obj, &reason), "KSPGetConvergedReason");
      iterations = std::max(iterations, static_cast<int>(count));
      converged  = converged && reason > 0;
    }
    check(KSPMonitorCancel(ksp_obj), "KSPMonitorCancel");

    // the joint residual, and the solution into the electric field
    float64 rr = 0;
    for (int c = 0; c < 3; ++c) {
      PetscReal norm = 0;
      check(MatMult(matrix, sol[c], work), "MatMult");
      check(VecAYPX(work, -1.0, rhs[c]), "VecAYPX");
      check(VecNorm(work, NORM_2, &norm), "VecNorm");
      rr += norm * norm;
      accessor.select_component(c);
      distribute(accessor, sol[c]);
    }

    stats.iterations        = iterations;
    stats.residual_norm     = std::sqrt(rr);
    stats.source_norm       = source_norm;
    stats.relative_residual = stats.residual_norm / (source_norm + 1.0e-32);
    stats.converged         = converged;
    if (!std::isfinite(stats.relative_residual)) {
      throw std::runtime_error("Hybrid PETSc Ohm's law solver produced a non-finite residual");
    }
  }

protected:
  /// the constant part of the matrix: the Laplacian, with the constant part of the diagonal
  int set_matrix() override
  {
    const float64 diagonal = coefficients.diagonal_minus_2_laplacian;
    if (dims[0] >= 2) {
      elliptic::build_poisson_matrix_3d(matrix, dm_obj, diagonal, -coefficients.laplacian_x,
                                        -coefficients.laplacian_y, -coefficients.laplacian_z);
    } else if (dims[1] >= 2) {
      elliptic::build_poisson_matrix_2d(matrix, dm_obj, diagonal, -coefficients.laplacian_x,
                                        -coefficients.laplacian_y);
    } else {
      elliptic::build_poisson_matrix_1d(matrix, dm_obj, diagonal, -coefficients.laplacian_x);
    }
    return 0;
  }

private:
  OhmCoefficients    coefficients;
  std::vector<int>   mapped_index;
  std::array<Vec, 3> rhs  = {nullptr, nullptr, nullptr};
  std::array<Vec, 3> sol  = {nullptr, nullptr, nullptr};
  Vec                work = nullptr;

  /// the quantity of the chunks that the accessor packs into the global vector target
  void gather(Accessor& accessor, Vec target)
  {
    accessor.pack(src_buf.data(), static_cast<int>(src_buf.size()));
    scatter->scatter_forward_begin(vector_src_l, target);
    scatter->scatter_forward_end(vector_src_l, target);
  }

  /// the global vector source into the electric field component of the accessor
  void distribute(Accessor& accessor, Vec source)
  {
    scatter->scatter_reverse_begin(vector_sol_l, source);
    scatter->scatter_reverse_end(vector_sol_l, source);
    accessor.unpack(sol_buf.data(), static_cast<int>(sol_buf.size()));
  }
};

HybridOhmPetsc::HybridOhmPetsc(const Dims3D& global_dims, const OhmCoefficients& coefficients,
                               const OhmSolverConfig& config)
    : HybridOhm(global_dims, coefficients, config),
      impl(std::make_unique<Impl>(global_dims, coefficients))
{
}

HybridOhmPetsc::~HybridOhmPetsc() = default;

int HybridOhmPetsc::update_mapping(elliptic::ChunkAccessor& accessor)
{
  return impl->update_mapping(accessor);
}

int HybridOhmPetsc::copy_chunk_to_src(elliptic::ChunkAccessor& accessor)
{
  // solve() moves every quantity itself
  return accessor.get_num_grids_total();
}

int HybridOhmPetsc::copy_sol_to_chunk(elliptic::ChunkAccessor& accessor)
{
  return accessor.get_num_grids_total();
}

int HybridOhmPetsc::set_option(const nlohmann::json& config)
{
  return impl->set_option(config);
}

int HybridOhmPetsc::solve(elliptic::ChunkAccessor& accessor)
{
  auto* ohm_accessor = as_ohm_accessor(accessor);
  if (ohm_accessor == nullptr) {
    return 1;
  }
  stats = {};
  impl->run(*ohm_accessor, config, monitor, stats);
  return 0;
}
} // namespace hybrid
