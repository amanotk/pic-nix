// -*- C++ -*-
#ifndef _HYBRID_ENGINE_OHM_SOLVER_HPP_
#define _HYBRID_ENGINE_OHM_SOLVER_HPP_

#include "engine/ohm_source.hpp"
#include "nix/array_types.hpp"

#include <functional>
#include <utility>

namespace hybrid::engine
{
struct OhmSolveStats {
  int     iterations        = 0;
  float64 residual_norm     = 0;
  float64 source_norm       = 0;
  float64 relative_residual = 0;
  bool    converged         = false;
};

struct OhmSystemView {
  nix::Array4D<float64>& electric_field;
  nix::Array4D<float64>& source;
  int                    Lbx;
  int                    Ubx;
  int                    Lby;
  int                    Uby;
  int                    Lbz;
  int                    Ubz;
};

using OhmSystemOperation = std::function<void(OhmSystemView&)>;

struct OhmSolveContext {
  std::function<void(const OhmSystemOperation&)>               for_each_system;
  std::function<void()>                                        exchange_electric;
  std::function<std::pair<float64, float64>(float64, float64)> global_reduce;
  std::function<void(int, const OhmSolveStats&)>               record_iteration;
};

class OhmSolver
{
public:
  virtual ~OhmSolver()                                  = default;
  virtual OhmSolveStats solve(OhmSolveContext& context) = 0;
};

struct OhmSolverCoefficients {
  float64 laplacian_x;
  float64 laplacian_y;
  float64 laplacian_z;
  float64 diagonal_minus_2_laplacian;
};

///
/// Coefficients of the discrete Ohm's law: the Laplacian (c / delta)^2 along each dimension and
/// the diagonal. Along a dimension without extent the ghost cells copy the interior, so the
/// Laplacian vanishes there; its coefficient is zero, which only removes a term that slows the
/// convergence of SSOR2 (the ghost cells hold the previous iterate during a sweep).
///
inline OhmSolverCoefficients compute_ssor2_coefficients(float64 light_speed, float64 spacing_x,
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

inline float64 ssor2_update(const float64 src[num_ohm_source_components], const float64 left,
                            const float64 right, const float64 back, const float64 front,
                            const float64 down, const float64 up,
                            const OhmSolverCoefficients& coeff, int component)
{
  return (src[component] + coeff.laplacian_x * (left + right) + coeff.laplacian_y * (back + front) +
          coeff.laplacian_z * (down + up)) /
         (src[current_component::charge] + coeff.diagonal_minus_2_laplacian);
}

inline float64 ssor2_residual(const float64 src[num_ohm_source_components], const float64 eb,
                              const float64 left, const float64 right, const float64 back,
                              const float64 front, const float64 down, const float64 up,
                              const OhmSolverCoefficients& coeff, int component)
{
  const float64 coefficient = src[current_component::charge] + coeff.diagonal_minus_2_laplacian;
  return eb * coefficient - (src[component] + coeff.laplacian_x * (left + right) +
                             coeff.laplacian_y * (back + front) + coeff.laplacian_z * (down + up));
}

inline bool ssor2_converged(float64 error_sum, float64 norm_sum, float64 tolerance, int iteration,
                            int max_iterations)
{
  static_cast<void>(iteration);
  static_cast<void>(max_iterations);
  const float64 relative_error = std::sqrt(error_sum) / (std::sqrt(norm_sum) + 1.0e-32);
  return relative_error < tolerance;
}
} // namespace hybrid::engine

#endif
