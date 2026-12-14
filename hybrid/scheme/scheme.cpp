// -*- C++ -*-
#include "scheme.hpp"

#include "pcc2.hpp"
#include "rk3.hpp"

#include <stdexcept>

namespace hybrid
{
PushParameters make_push_parameters(const Model& model, HybridChunk& chunk, float64 delt,
                                    float64 electron_entropy, const engine::Ssor2Config& ssor2,
                                    float64 cfl_limit)
{
  auto          data            = chunk.state();
  const float64 light_speed     = data.light_speed;
  const float64 adiabatic_index = data.adiabatic_index;
  const float64 delx            = chunk.get_delx();
  const float64 dely            = chunk.get_dely();
  const float64 delz            = chunk.get_delz();

  // Charge-to-mass ratios for the unit ion mass density (see Units): qmi = c / lp makes the ion
  // inertial length c / omega_pi = lp (omega_pi^2 = rho qmi^2), and qme = -mie * qmi. Without a
  // charged ion fluid (standard hybrid) qmi = 0, as in the legacy code.
  const float64 qmi = model.fluid_ion_charge_to_mass();
  const float64 qme = model.units.electron_charge_to_mass();

  return {
      delt,
      {light_speed, adiabatic_index, qme, qmi, electron_entropy},
      {delx, dely, delz},
      engine::compute_ssor2_coefficients(light_speed, delx, dely, delz, chunk.has_xdim(),
                                         chunk.has_ydim(), chunk.has_zdim()),
      ssor2,
      cfl_limit,
  };
}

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
