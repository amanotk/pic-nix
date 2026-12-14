// -*- C++ -*-
#include "scheme.hpp"

#include "pcc2.hpp"
#include "rk3.hpp"

#include <stdexcept>

namespace hybrid
{
std::unique_ptr<Scheme> make_scheme(const Model& model)
{
  // the scheme of the configuration (checked against the model by normalize_parameters), or the
  // default of the model
  const std::string name = model.scheme.empty() ? model_schemes(model.kind).front() : model.scheme;
  if (model.kind == ModelKind::Qntf && name == "rk3") {
    return std::make_unique<QntfRk3Scheme>();
  }
  if (model.kind == ModelKind::Hybrid && name == "pcc2") {
    return std::make_unique<HybridPcc2Scheme>();
  }
  throw std::invalid_argument("Hybrid model \"" + std::string(model_name(model.kind)) +
                              "\" has no scheme \"" + name + "\"");
}
} // namespace hybrid
