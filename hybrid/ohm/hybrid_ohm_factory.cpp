// -*- C++ -*-
#include "hybrid_ohm_factory.hpp"

#include "hybrid_ohm_cg.hpp"
#include "hybrid_ohm_ssor2.hpp"

#include <stdexcept>

namespace hybrid
{
std::shared_ptr<HybridOhm> make_ohm_solver(const Dims3D&          global_dims,
                                           const OhmCoefficients& coefficients,
                                           const OhmSolverConfig& config)
{
  if (config.name == "ssor2") {
    return std::make_shared<HybridOhmSsor2>(global_dims, coefficients, config);
  }
  if (config.name == "cg") {
    return std::make_shared<HybridOhmCg>(global_dims, coefficients, config);
  }
  throw std::invalid_argument("Hybrid ohm_solver \"" + config.name +
                              "\" is unknown (available: \"ssor2\", \"cg\")");
}
} // namespace hybrid
