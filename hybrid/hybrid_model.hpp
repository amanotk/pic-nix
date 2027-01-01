// -*- C++ -*-
#ifndef _HYBRID_MODEL_HPP_
#define _HYBRID_MODEL_HPP_

#include "hybrid.hpp"

#include <algorithm>
#include <cmath>
#include <ostream>
#include <string>
#include <vector>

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
/// The unit ion mass density has the ion inertial length `di` (in grid units of length), so the
/// ion charge-to-mass ratio is `cc / di` and the electron one `-mie` times that.
///
struct Units {
  float64 cc;    ///< speed of light
  float64 di;    ///< ion inertial length at the unit ion mass density
  float64 mie;   ///< ion-to-electron mass ratio
  float64 gamma; ///< adiabatic index

  /// charge-to-mass ratio of the ions (kinetic or fluid)
  float64 ion_charge_to_mass() const
  {
    return cc / di;
  }

  /// charge-to-mass ratio of the electron fluid; the operation order is kept for bitwise
  /// reproducibility
  float64 electron_charge_to_mass() const
  {
    return -cc * mie / di;
  }
};

///
/// @brief Model, units and species of a run
///
struct Model {
  ModelKind   kind                = ModelKind::Hybrid;
  Units       units               = {};
  bool        ion_fluid           = false; ///< the ion fluid carries charge
  int         num_kinetic_species = 0;
  std::string scheme;              ///< time integration scheme (`scheme` key)
  float64     resistivity     = 0; ///< eta of E = (eta / c) curl B (`resistivity` key)
  int         moment_filter   = 2; ///< filter passes on the kinetic moments (`moment_filter` key)
  int         electric_filter = 2; ///< filter passes on E after Ohm's law (`electric_filter` key)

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

/// time integration schemes of a model; the first is its default
inline std::vector<std::string> model_schemes(ModelKind kind)
{
  return kind == ModelKind::Qntf ? std::vector<std::string>{"rk3"}
                                 : std::vector<std::string>{"ab3", "pcc2"};
}

inline constexpr float64 default_mie = 100.0; ///< ion-to-electron mass ratio (`mie` key)

/// units from the configuration parameters (`cc` and `gamma` are required, `di` defaults to 1 and
/// `mie` to 100)
inline Units make_units(const nix::json& parameter)
{
  return {parameter.at("cc").get<float64>(), parameter.value("di", 1.0),
          parameter.value("mie", default_mie), parameter.at("gamma").get<float64>()};
}

///
/// @brief Check the model parameters and fill in their defaults
///
/// Runs in HybridCfgParser::validate(), before any chunk is set up. `Ns` defaults to 0, and
/// `model` to `qntf` for `Ns = 0` and `hybrid` otherwise. A `qntf` model needs `Ns = 0`, a
/// `hybrid` model `Ns > 0`. `scheme` defaults to the first scheme of the model and must be one of
/// them; `integrator` is accepted as its former name and renamed to `scheme`, and giving both is
/// an error. `moment_filter` and `electric_filter` of a `hybrid` model default to the filter
/// passes of the scheme. `order`, also of a `hybrid` model only, must be from 1 to 4. `lp` is
/// likewise the former name of `di`. `mie` defaults to 100, also for an example that reads it.
/// `cc`, `di` and `mie` must be positive and finite, and `gamma` finite and above one, where given.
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
  ModelKind         kind;
  if (model == "qntf") {
    if (num_species != 0) {
      error << "Hybrid model \"qntf\" has no kinetic species: it requires Ns = 0\n";
      return false;
    }
    kind = ModelKind::Qntf;
  } else if (model == "hybrid") {
    if (num_species == 0) {
      error << "Hybrid model \"hybrid\" requires kinetic species (Ns > 0)\n";
      return false;
    }
    kind = ModelKind::Hybrid;
  } else {
    error << "Hybrid `model` must be \"qntf\" or \"hybrid\": " << model << "\n";
    return false;
  }

  // time integration scheme; `integrator` is its former name
  if (parameter.contains("integrator")) {
    if (parameter.contains("scheme")) {
      error << "Hybrid `integrator` is the former name of `scheme`: give only `scheme`\n";
      return false;
    }
    parameter["scheme"] = parameter["integrator"];
    parameter.erase("integrator");
  }
  const auto schemes = model_schemes(kind);
  if (!parameter.contains("scheme")) {
    parameter["scheme"] = schemes.front();
  }
  if (!parameter["scheme"].is_string() ||
      std::find(schemes.begin(), schemes.end(), parameter["scheme"].get<std::string>()) ==
          schemes.end()) {
    error << "Hybrid model \"" << model << "\" uses the scheme";
    for (size_t i = 0; i < schemes.size(); ++i) {
      error << (i == 0 ? " \"" : ", \"") << schemes[i] << "\"";
    }
    error << "\n";
    return false;
  }

  // passes of the 1-2-1 filter
  const bool ab3 = parameter["scheme"] == "ab3";
  for (const auto& [name, passes] :
       {std::pair<const char*, int>{"moment_filter", 2}, {"electric_filter", ab3 ? 1 : 2}}) {
    if (kind == ModelKind::Qntf) {
      if (parameter.contains(name)) {
        error << "Hybrid `" << name << "` applies only to the model \"hybrid\"\n";
        return false;
      }
      continue;
    }
    if (!parameter.contains(name)) {
      parameter[name] = passes;
    }
    if (!parameter[name].is_number_integer() || parameter[name].get<int>() < 0) {
      error << "Hybrid `" << name << "` (the number of filter passes) must be a nonnegative "
            << "integer\n";
      return false;
    }
  }

  // order of the shape function of the particles
  if (parameter.contains("order")) {
    if (kind == ModelKind::Qntf) {
      error << "Hybrid `order` applies only to the model \"hybrid\"\n";
      return false;
    }
    const auto& value = parameter["order"];
    if (!value.is_number_integer() || value.get<int>() < 1 || value.get<int>() > 4) {
      error << "Hybrid `order` (of the shape function) must be 1, 2, 3 or 4\n";
      return false;
    }
  }

  // ion inertial length; `lp` is its former name
  if (parameter.contains("lp")) {
    if (parameter.contains("di")) {
      error << "Hybrid `lp` is the former name of `di`: give only `di`\n";
      return false;
    }
    parameter["di"] = parameter["lp"];
    parameter.erase("lp");
  }

  if (parameter.contains("resistivity")) {
    const auto& value = parameter["resistivity"];
    if (!value.is_number() || !std::isfinite(value.get<float64>()) || value.get<float64>() < 0) {
      error << "Hybrid `resistivity` must be nonnegative and finite\n";
      return false;
    }
  }

  if (!parameter.contains("mie")) {
    parameter["mie"] = default_mie;
  }
  for (const char* name : {"cc", "di", "mie"}) {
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
  model.scheme              = parameter.at("scheme").get<std::string>();
  model.resistivity         = parameter.value("resistivity", 0.0);
  model.moment_filter       = parameter.value("moment_filter", model.moment_filter);
  model.electric_filter     = parameter.value("electric_filter", model.electric_filter);
  return model;
}
} // namespace hybrid

#endif
