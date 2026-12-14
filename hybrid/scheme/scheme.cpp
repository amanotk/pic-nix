// -*- C++ -*-
#include "scheme.hpp"

#include "pcc2.hpp"
#include "rk3.hpp"

#include <stdexcept>

namespace hybrid
{
std::unique_ptr<Scheme> make_scheme(const Model& model)
{
  switch (model.kind) {
  case ModelKind::Qntf:
    return std::make_unique<QntfRk3Scheme>();
  case ModelKind::Hybrid:
    return std::make_unique<HybridPcc2Scheme>();
  }
  throw std::invalid_argument("Hybrid model without a scheme");
}
} // namespace hybrid
