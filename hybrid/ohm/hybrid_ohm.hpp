// -*- C++ -*-
#ifndef _HYBRID_OHM_HYBRID_OHM_HPP_
#define _HYBRID_OHM_HYBRID_OHM_HPP_

#include "hybrid.hpp"

#include "engine/interpolation.hpp"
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
  std::string name           = "cg"; ///< backend (see make_ohm_solver)
  int         max_iterations = 100;
  float64     tolerance      = 1.0e-5;   ///< relative residual at which the solver stops
  std::string preconditioner = "jacobi"; ///< of the "cg" backend (see HybridOhmCg)
};

///
/// Coefficients of the discrete Ohm's law: the Laplacian (c / delta)^2 along each dimension and
/// the constant part 2 * sum of the diagonal (the charge moment of the cell is the other part).
/// The Laplacian vanishes along a dimension without extent: its coefficient is zero there, and the
/// native solvers do not read the neighbors.
///
struct OhmCoefficients {
  float64 laplacian_x;
  float64 laplacian_y;
  float64 laplacian_z;
  float64 diagonal_minus_2_laplacian;

  /// add the neighbors of a cell weighted with the Laplacian to sum, for component c of
  /// v [z, y, x, c], along the dimensions with extent
  template <bool HasZ, bool HasY, bool HasX>
  float64 neighbor_sum(const nix::Array4D<float64>& v, int iz, int iy, int ix, int c,
                       float64 sum = 0) const
  {
    if constexpr (HasX) {
      sum += laplacian_x * (v(iz, iy, ix - 1, c) + v(iz, iy, ix + 1, c));
    }
    if constexpr (HasY) {
      sum += laplacian_y * (v(iz, iy - 1, ix, c) + v(iz, iy + 1, ix, c));
    }
    if constexpr (HasZ) {
      sum += laplacian_z * (v(iz - 1, iy, ix, c) + v(iz + 1, iy, ix, c));
    }
    return sum;
  }
};

///
/// Call function(neighbor_sum) with OhmCoefficients::neighbor_sum() of the dimensions with extent,
/// so that a loop of a solver is compiled for each combination of them.
///
template <typename Function>
void dispatch_neighbor_sum(const OhmCoefficients& coefficients, Function&& function)
{
  engine::dispatch_dimensions(
      coefficients.laplacian_z != 0, coefficients.laplacian_y != 0, coefficients.laplacian_x != 0,
      [&](auto z, auto y, auto x) {
        function([&coefficients](const nix::Array4D<float64>& v, int iz, int iy, int ix, int c,
                                 float64 sum = 0) {
          return coefficients
              .template neighbor_sum<decltype(z)::value, decltype(y)::value, decltype(x)::value>(
                  v, iz, iy, ix, c, sum);
        });
      });
}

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
  /// the halo exchange of the electric field and global sums. pack() and unpack() move values
  /// between the interior cells and a flat buffer in chunk order: pack() reads the quantity of
  /// select_quantity() (a component of the right-hand side by default), and unpack() writes the
  /// component of select_component() of the electric field.
  ///
  class Accessor : public elliptic::ChunkAccessor
  {
  public:
    /// what pack() reads
    enum class Quantity {
      Source,        ///< the component of the right-hand side S
      Charge,        ///< the charge moment q (the variable part of the diagonal)
      ElectricField, ///< the component of the electric field (an initial guess)
    };

    /// the system of a chunk
    virtual engine::OhmSystemView get_system(int index) const = 0;

    /// refresh the ghost cells of the electric field of every chunk that the stencil reads: one
    /// layer at each face along the dimensions with extent
    virtual void exchange_electric() = 0;

    /// whether the chunk touches a non-periodic domain boundary
    virtual bool has_boundary(int index) const
    {
      static_cast<void>(index);
      return false;
    }

    /// apply only the boundary condition of the domain to the electric field of a chunk, without
    /// any communication
    virtual void set_boundary_electric(int index)
    {
      static_cast<void>(index);
    }

    /// global sums of count values, in place
    virtual void allreduce_sum(float64* values, int count) = 0;

    /// the component (0, 1, 2 for x, y, z) that pack() and unpack() move
    void select_component(int component);

    /// the quantity that pack() reads
    void select_quantity(Quantity quantity);

    void build_global_index(std::vector<int>& index, Dims3D dims) const override;
    int  pack(float64* buffer, int size) override;
    int  unpack(float64* buffer, int size) override;
    int  get_num_grids_per_chunk() const override;
    int  get_num_grids_total() const override;

  protected:
    int      component = 0;
    Quantity quantity  = Quantity::Source;
  };

  HybridOhm(const Dims3D& global_dims, const OhmCoefficients& coefficients,
            const OhmSolverConfig& config);

  ~HybridOhm() override = default;

  /// options of the backend (`[parameter.ohm_petsc]` for "petsc"); none for the others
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
