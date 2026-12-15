// -*- C++ -*-
#ifndef _HYBRID_OHM_HYBRID_OHM_HPP_
#define _HYBRID_OHM_HYBRID_OHM_HPP_

#include "hybrid.hpp"

#include "engine/ohm_bridge.hpp"

#include "elliptic/chunk_accessor.hpp"
#include "elliptic/elliptic.hpp"

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace hybrid
{
/// result of an Ohm's law solve
struct OhmSolveStats {
  int     iterations        = 0;
  float64 residual_norm     = 0;
  float64 source_norm       = 0;
  float64 relative_residual = 0;
  bool    converged         = false;
};

/// solver of Ohm's law and its stopping criteria
struct OhmSolverConfig {
  std::string name           = "ssor2"; ///< backend (see make_ohm_solver)
  int         max_iterations = 100;
  float64     tolerance      = 1.0e-5;   ///< relative residual at which the solver stops
  std::string preconditioner = "jacobi"; ///< of the "cg" backend (see HybridOhmCg)
};

///
/// Coefficients of the discrete Ohm's law: the Laplacian (c / delta)^2 along each dimension and
/// the constant part 2 * sum of the diagonal (the charge moment of the cell is the other part).
/// Along a dimension without extent the ghost cells copy the interior, so the Laplacian vanishes
/// there; its coefficient is zero, which only removes a term that slows the convergence of
/// SSOR2 (the ghost cells hold the previous iterate during a sweep).
///
struct OhmCoefficients {
  float64 laplacian_x;
  float64 laplacian_y;
  float64 laplacian_z;
  float64 diagonal_minus_2_laplacian;
};

inline OhmCoefficients compute_ohm_coefficients(float64 light_speed, float64 spacing_x,
                                                float64 spacing_y, float64 spacing_z,
                                                bool has_x = true, bool has_y = true,
                                                bool has_z = true)
{
  const float64 cdx = light_speed / spacing_x;
  const float64 cdy = light_speed / spacing_y;
  const float64 cdz = light_speed / spacing_z;
  const float64 cx  = has_x ? cdx * cdx : 0.0;
  const float64 cy  = has_y ? cdy * cdy : 0.0;
  const float64 cz  = has_z ? cdz * cdz : 0.0;
  return {cx, cy, cz, 2 * (cx + cy + cz)};
}

///
/// Ohm's law as an elliptic problem for the electric field (the counterpart of PicPoisson). For
/// each cell and each component of E,
///
///   (q + 2 sum_d k_d) E - sum_d k_d (E[d-1] + E[d+1]) = S,   k_d = (c / delta_d)^2,
///
/// with the charge moment q in source[..., 0] and S in source[..., 1..3]. The backends derive
/// from this class (see make_ohm_solver).
///
class HybridOhm : public elliptic::SolverInterface
{
public:
  using Monitor = std::function<void(int, const OhmSolveStats&)>;

  ///
  /// The systems of the chunks of a rank, with the operations a solver needs from their owner:
  /// the halo exchange of the electric field and global sums. pack() and unpack() move one
  /// component (select_component()) of the right-hand side and of the electric field between
  /// the interior cells and a flat buffer in chunk order.
  ///
  class Accessor : public elliptic::ChunkAccessor
  {
  public:
    /// the system of a chunk
    virtual engine::OhmSystemView get_system(int index) const = 0;

    /// refresh the ghost cells of the electric field of every chunk
    virtual void exchange_electric() = 0;

    /// global sums of two values
    virtual std::pair<float64, float64> allreduce_sum(float64 first, float64 second) = 0;

    /// the component (0, 1, 2 for x, y, z) that pack() and unpack() move
    void select_component(int component);

    void build_global_index(std::vector<int>& index, Dims3D dims) const override;
    int  pack(float64* buffer, int size) override;
    int  unpack(float64* buffer, int size) override;
    int  get_num_grids_per_chunk() const override;
    int  get_num_grids_total() const override;

  protected:
    int component = 0;
  };

  HybridOhm(const Dims3D& global_dims, const OhmCoefficients& coefficients,
            const OhmSolverConfig& config);

  ~HybridOhm() override = default;

  /// no backend options yet
  int set_option(const nlohmann::json& config) override;

  /// called after each iteration with its number and the state of the solve
  void set_monitor(Monitor monitor);

  /// result of the last solve
  const OhmSolveStats& get_stats() const;

  const OhmSolverConfig& get_config() const;

protected:
  Dims3D          global_dims;
  OhmCoefficients coefficients;
  OhmSolverConfig config;
  Monitor         monitor;
  OhmSolveStats   stats;

  /// the accessor of a solve, or nullptr (with an error message) for another kind
  static Accessor* as_ohm_accessor(elliptic::ChunkAccessor& accessor);
};
} // namespace hybrid

#endif
