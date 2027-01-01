// -*- C++ -*-
#include "scheme.hpp"

#include "ab3.hpp"
#include "pcc2.hpp"
#include "rk3.hpp"

#include "engine/resistivity.hpp"

#include <stdexcept>

namespace hybrid
{
PushParameters make_push_parameters(const Model& model, HybridChunk& chunk, float64 delt,
                                    float64 cfl_limit)
{
  auto          data            = chunk.state();
  const float64 light_speed     = data.light_speed;
  const float64 adiabatic_index = data.adiabatic_index;
  const float64 delx            = chunk.get_delx();
  const float64 dely            = chunk.get_dely();
  const float64 delz            = chunk.get_delz();

  // Charge-to-mass ratios for the unit ion mass density (see Units): qmi = c / di makes the ion
  // inertial length c / omega_pi = di (omega_pi^2 = rho qmi^2), and qme = -mie * qmi. Without a
  // charged ion fluid (standard hybrid) qmi = 0, as in the legacy code.
  const float64 qmi = model.fluid_ion_charge_to_mass();
  const float64 qme = model.units.electron_charge_to_mass();

  return {
      delt,      {light_speed, adiabatic_index, qme, qmi},        {delx, dely, delz},
      cfl_limit, model.resistivity / (light_speed * light_speed),
  };
}

nix::Array4D<float64> Scheme::get_particle_field(HybridChunk& chunk, const PushParameters& param,
                                                 int layer) const
{
  auto                  data  = chunk.state();
  nix::Array4D<float64> field = data.field_cell;
  if (param.eta > 0) {
    const auto stride = chunk.get_stride();
    for (int iz = data.Lbz - layer * stride[0]; iz <= data.Ubz + layer * stride[0]; ++iz) {
      for (int iy = data.Lby - layer * stride[1]; iy <= data.Uby + layer * stride[1]; ++iy) {
        for (int ix = data.Lbx - layer * stride[2]; ix <= data.Ubx + layer * stride[2]; ++ix) {
          float64 electric[num_vector_components];
          engine::resistive_electric(data.field_cell, iz, iy, ix, stride, param.spacing,
                                     param.fluid.light_speed, param.eta, electric);
          for (int c = 0; c < num_vector_components; ++c) {
            field(iz, iy, ix, field_component::electric_x + c) -= electric[c];
          }
        }
      }
    }
  }
  return field;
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
  if (model.kind == ModelKind::Hybrid && name == "ab3") {
    return std::make_unique<HybridAb3Scheme>();
  }
  throw std::invalid_argument("Hybrid model \"" + std::string(model_name(model.kind)) +
                              "\" has no scheme \"" + name + "\"");
}
} // namespace hybrid
