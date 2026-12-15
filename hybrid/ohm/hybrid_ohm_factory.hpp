// -*- C++ -*-
#ifndef _HYBRID_OHM_HYBRID_OHM_FACTORY_HPP_
#define _HYBRID_OHM_HYBRID_OHM_FACTORY_HPP_

#include "hybrid_ohm.hpp"

#include <memory>

namespace hybrid
{
/// the Ohm's law solver named by config.name (`ohm_solver`): "ssor2" or "cg"
std::shared_ptr<HybridOhm> make_ohm_solver(const Dims3D&          global_dims,
                                           const OhmCoefficients& coefficients,
                                           const OhmSolverConfig& config);
} // namespace hybrid

#endif
