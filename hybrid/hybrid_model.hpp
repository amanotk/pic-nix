// -*- C++ -*-
#ifndef _HYBRID_MODEL_HPP_
#define _HYBRID_MODEL_HPP_

#include "hybrid.hpp"

#include <cmath>
#include <ostream>
#include <string>

namespace hybrid
{
///
/// @brief Model of a Hybrid run, chosen by the `model` configuration key
///
/// - `qntf`: the quasi-neutral two-fluid model (electron and ion fluids, no kinetic species).
/// - `hybrid`: kinetic species with fluid electrons. The ion fluid carries charge only when the
///   example gives it a nonzero initial density (generalized hybrid); otherwise its
///   charge-to-mass ratio is zero (standard hybrid). See HybridApplication::infer_ion_fluid.
///
enum class ModelKind {
  Qntf,
  Hybrid,
};

///
/// @brief Normalization constants of a run
///
/// The unit ion mass density has the ion inertial length `lp` (in grid units of length), so the
/// ion charge-to-mass ratio is `cc / lp` and the electron one `-mie` times that.
///
struct Units {
  float64 cc;    ///< speed of light
  float64 lp;    ///< ion inertial length at the unit ion mass density
  float64 mie;   ///< ion-to-electron mass ratio
  float64 gamma; ///< adiabatic index

  /// charge-to-mass ratio of the ions (kinetic or fluid)
  float64 ion_charge_to_mass() const
  {
    return cc / lp;
  }

  /// charge-to-mass ratio of the electron fluid; the operation order is kept for bitwise
  /// reproducibility
  float64 electron_charge_to_mass() const
  {
    return -cc * mie / lp;
  }
};

///
/// @brief Model, units and species of a run
///
struct Model {
  ModelKind kind                = ModelKind::Hybrid;
  Units     units               = {};
  bool      ion_fluid           = false; ///< the ion fluid carries charge
  int       num_kinetic_species = 0;

  /// charge-to-mass ratio of the ion fluid: zero without a charged ion fluid (standard hybrid).
  /// Kinetic charges use units.ion_charge_to_mass() instead.
  float64 fluid_ion_charge_to_mass() const
  {
    return ion_fluid ? units.ion_charge_to_mass() : 0.0;
  }
};

/// name of a model in the configuration
inline const char* model_name(ModelKind kind)
{
  return kind == ModelKind::Qntf ? "qntf" : "hybrid";
}

/// units from the configuration parameters (`cc` and `gamma` are required, `lp` defaults to 1 and
/// `mie` to 100)
inline Units make_units(const nix::json& parameter)
{
  return {parameter.at("cc").get<float64>(), parameter.value("lp", 1.0),
          parameter.value("mie", 100.0), parameter.at("gamma").get<float64>()};
}

///
/// @brief Check the model parameters and fill in their defaults
///
/// Runs in HybridCfgParser::validate(), before any chunk is set up. `Ns` defaults to 0, and
/// `model` to `qntf` for `Ns = 0` and `hybrid` otherwise. A `qntf` model needs `Ns = 0`, a
/// `hybrid` model `Ns > 0`, and the integrator must be the one of the model. `cc`, `lp` and `mie`
/// must be positive and finite, and `gamma` finite and above one, where given.
///
/// @return false after writing the reason to error if the parameters are invalid
///
inline bool normalize_parameters(nix::json& parameter, std::ostream& error)
{
  if (!parameter.contains("Ns")) {
    parameter["Ns"] = 0;
  }
  if (!parameter["Ns"].is_number_integer() || parameter["Ns"].get<int>() < 0) {
    error << "Hybrid `Ns` (the number of kinetic species) must be a nonnegative integer\n";
    return false;
  }
  const int num_species = parameter["Ns"].get<int>();

  if (!parameter.contains("model")) {
    parameter["model"] = num_species > 0 ? "hybrid" : "qntf";
  }
  if (!parameter["model"].is_string()) {
    error << "Hybrid `model` must be \"qntf\" or \"hybrid\"\n";
    return false;
  }
  const std::string model = parameter["model"].get<std::string>();
  std::string       integrator;
  if (model == "qntf") {
    if (num_species != 0) {
      error << "Hybrid model \"qntf\" has no kinetic species: it requires Ns = 0\n";
      return false;
    }
    integrator = "rk3";
  } else if (model == "hybrid") {
    if (num_species == 0) {
      error << "Hybrid model \"hybrid\" requires kinetic species (Ns > 0)\n";
      return false;
    }
    integrator = "pcc2";
  } else {
    error << "Hybrid `model` must be \"qntf\" or \"hybrid\": " << model << "\n";
    return false;
  }
  if (parameter.contains("integrator") &&
      (!parameter["integrator"].is_string() ||
       parameter["integrator"].get<std::string>() != integrator)) {
    error << "Hybrid model \"" << model << "\" uses the integrator \"" << integrator << "\"\n";
    return false;
  }

  for (const char* name : {"cc", "lp", "mie"}) {
    if (parameter.contains(name)) {
      const auto& value = parameter[name];
      if (!value.is_number() || !std::isfinite(value.get<float64>()) || value.get<float64>() <= 0) {
        error << "Hybrid `" << name << "` must be positive and finite\n";
        return false;
      }
    }
  }
  if (parameter.contains("gamma")) {
    const auto& value = parameter["gamma"];
    if (!value.is_number() || !std::isfinite(value.get<float64>()) || value.get<float64>() <= 1) {
      error << "Hybrid `gamma` (the adiabatic index) must be finite and above one\n";
      return false;
    }
  }
  return true;
}

///
/// @brief Model of normalized parameters (see normalize_parameters)
///
/// The ion fluid is charged for `qntf`; for `hybrid` it is left uncharged here and decided from
/// the initial state by the application.
///
inline Model make_model(const nix::json& parameter)
{
  Model model;
  model.kind =
      parameter.at("model").get<std::string>() == "qntf" ? ModelKind::Qntf : ModelKind::Hybrid;
  model.units               = make_units(parameter);
  model.num_kinetic_species = parameter.at("Ns").get<int>();
  model.ion_fluid           = model.kind == ModelKind::Qntf;
  return model;
}
} // namespace hybrid

#endif
