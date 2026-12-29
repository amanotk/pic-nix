// -*- C++ -*-
#include "field_fluid.hpp"

#include "workspace.hpp"

#include "engine/entropy.hpp"
#include "engine/mc2.hpp"
#include "engine/resistivity.hpp"

#include <algorithm>
#include <cmath>

namespace hybrid::component
{
namespace
{
/// c * rot(B) of the work cell field in the interior cells; stride (z, y, x) is the neighbor
/// offset, 0 along a dimension without extent
void compute_curl_b(const CellRange& range, StageWorkspace& w, const engine::GridSpacing& spacing,
                    float64 light_speed, const std::array<int, 3>& stride)
{
  auto&     b  = w.work_field_cell;
  const int sz = stride[0];
  const int sy = stride[1];
  const int sx = stride[2];
  for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
    for (int iy = range.Lby; iy <= range.Uby; ++iy) {
      for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
        engine::curl_magnetic(&b(iz, iy, ix + sx, 0), &b(iz, iy, ix - sx, 0),
                              &b(iz, iy + sy, ix, 0), &b(iz, iy - sy, ix, 0),
                              &b(iz + sz, iy, ix, 0), &b(iz - sz, iy, ix, 0), spacing, light_speed,
                              &w.curl_b(iz, iy, ix, 0));
      }
    }
  }
}

/// MC2 fluid fluxes at the faces and HLL electric field at the edges from the work state
void compute_mc2_flux(StageWorkspace& w, float64 light_speed, const PushParameters& param)
{
  w.mc2.compute_face_fluxes(w.work_fluid, w.work_field_cell, w.work_field_staggered, param.delt,
                            param.fluid);
  w.mc2.compute_edge_electric(light_speed);
}

/// change of the electron entropy over the time step from the work state; it must run before the
/// fluid of the stage is overwritten
void compute_entropy_increment(HybridChunk& chunk, StageWorkspace& w, const PushParameters& param)
{
  const auto range  = chunk.cell_range();
  const auto stride = chunk.get_stride();
  for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
    for (int iy = range.Lby; iy <= range.Uby; ++iy) {
      for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
        w.entropy_increment(iz, iy, ix) = engine::entropy_increment(
            w.work_entropy, w.work_fluid, iz, iy, ix, stride, param.spacing, param.delt);
      }
    }
  }
}

///
/// eta J of the work state and the Ohmic heating of the electrons, eta J^2, added to the change of
/// their entropy; it must run before the magnetic field of the stage is overwritten
///
void compute_resistive_terms(HybridChunk& chunk, StageWorkspace& w, const PushParameters& param)
{
  const auto    range       = chunk.cell_range();
  const auto    stride      = chunk.get_stride();
  const float64 light_speed = chunk.state().light_speed;
  const float64 gamma       = param.fluid.adiabatic_index;
  for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
    for (int iy = range.Lby; iy <= range.Uby; ++iy) {
      for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
        float64* electric = &w.resistive_field(iz, iy, ix, 0);
        engine::resistive_electric(w.work_field_cell, iz, iy, ix, stride, param.spacing,
                                   light_speed, param.eta, electric);
        const float64 squared =
            electric[0] * electric[0] + electric[1] * electric[1] + electric[2] * electric[2];
        const float64 heating = squared / param.eta; // eta J^2
        const float64 density = w.work_fluid(iz, iy, ix, fluid_component::electron_density);
        w.entropy_increment(iz, iy, ix) +=
            param.delt * (gamma - 1) * heating / std::pow(density, gamma);
      }
    }
  }
}

///
/// Lorentz force and work of the kinetic species on the fluid, times the time step: their reaction
/// to the field that accelerates the particles, which is E - eta J in a resistive run
///
void kinetic_rhs(const StageWorkspace& w, int iz, int iy, int ix, const float64* field,
                 const float64* current, const PushParameters& param,
                 float64 rhs[num_conserved_components])
{
  if (param.eta == 0) {
    engine::fluid_rhs(param.delt, field, current, param.fluid, rhs);
    return;
  }
  float64 accelerating[num_field_components];
  std::copy_n(field, num_field_components, accelerating);
  for (int c = 0; c < num_vector_components; ++c) {
    accelerating[c] -= w.resistive_field(iz, iy, ix, c);
  }
  engine::fluid_rhs(param.delt, accelerating, current, param.fluid, rhs);
}

/// interpolate the staggered magnetic field to cell centers (needs its halo)
void magnetic_face_to_cell(HybridChunk& chunk, StageWorkspace& w)
{
  const auto range  = chunk.cell_range();
  const auto stride = chunk.get_stride();
  const int  sz     = stride[0];
  const int  sy     = stride[1];
  const int  sx     = stride[2];
  // one ghost cell along each dimension with extent (for rot B), none along the others
  for (int iz = range.Lbz - sz; iz <= range.Ubz + sz; ++iz) {
    for (int iy = range.Lby - sy; iy <= range.Uby + sy; ++iy) {
      for (int ix = range.Lbx - sx; ix <= range.Ubx + sx; ++ix) {
        w.work_field_cell(iz, iy, ix, field_component::magnetic_x) = engine::magnetic_face_to_cell(
            w.work_field_staggered(iz, iy, ix, field_component::magnetic_x),
            w.work_field_staggered(iz, iy, ix - sx, field_component::magnetic_x));
        w.work_field_cell(iz, iy, ix, field_component::magnetic_y) = engine::magnetic_face_to_cell(
            w.work_field_staggered(iz, iy, ix, field_component::magnetic_y),
            w.work_field_staggered(iz, iy - sy, ix, field_component::magnetic_y));
        w.work_field_cell(iz, iy, ix, field_component::magnetic_z) = engine::magnetic_face_to_cell(
            w.work_field_staggered(iz, iy, ix, field_component::magnetic_z),
            w.work_field_staggered(iz - sz, iy, ix, field_component::magnetic_z));
      }
    }
  }
}

/// advance the fluid from the accepted state with the MC2 fluxes
void advance_fluid(HybridChunk& chunk, StageWorkspace& w, const PushParameters& param)
{
  const auto& parameters = param.fluid;
  const auto& spacing    = param.spacing;
  auto        data       = chunk.state();
  const auto  range      = chunk.cell_range();
  const auto  stride     = chunk.get_stride();
  compute_curl_b(range, w, spacing, data.light_speed, stride);

  // conservative update from the accepted state, then recover primitive variables
  auto& flux = w.mc2.fluid_flux;
  for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
    for (int iy = range.Lby; iy <= range.Uby; ++iy) {
      for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
        const float64* current = &data.current_kinetic(iz, iy, ix, 0);
        const float64* field   = &w.work_field_cell(iz, iy, ix, 0);
        float64        uc[num_conserved_components];
        float64        rh[num_conserved_components];
        float64        vc[num_conserved_components];
        engine::conservative(&data.fluid(iz, iy, ix, 0), &data.field_cell(iz, iy, ix, 0),
                             parameters, uc);
        kinetic_rhs(w, iz, iy, ix, field, current, param, rh);
        engine::advance_conserved_fluid(
            uc, &flux(iz, iy, ix - stride[2], 0, 0), &flux(iz, iy, ix, 0, 0),
            &flux(iz, iy - stride[1], ix, 1, 0), &flux(iz, iy, ix, 1, 0),
            &flux(iz - stride[0], iy, ix, 2, 0), &flux(iz, iy, ix, 2, 0), rh, spacing, vc);
        w.work_entropy(iz, iy, ix, 0) =
            data.electron_entropy(iz, iy, ix, 0) + w.entropy_increment(iz, iy, ix);
        engine::primitive(vc, field, &w.curl_b(iz, iy, ix, 0), current,
                          w.work_entropy(iz, iy, ix, 0), parameters, &w.work_fluid(iz, iy, ix, 0));
      }
    }
  }
}

/// RK3 stage of the conservative fluid update into work_conserved; it uses the cell-centered
/// field of the stage, so it must run before magnetic_face_to_cell()
void advance_conserved_rk3(HybridChunk& chunk, Rk3Workspace& w,
                           const engine::Rk3Coefficients& coefficients, const PushParameters& param)
{
  const auto& parameters = param.fluid;
  const auto& spacing    = param.spacing;
  auto        data       = chunk.state();
  const auto  range      = chunk.cell_range();
  auto&       flux       = w.mc2.fluid_flux;
  const auto  stride     = chunk.get_stride();
  for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
    for (int iy = range.Lby; iy <= range.Uby; ++iy) {
      for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
        const float64* stage_field = &w.work_field_cell(iz, iy, ix, 0);
        float64        u0[num_conserved_components];
        float64        u1[num_conserved_components];
        float64        rh[num_conserved_components];
        engine::conservative(&data.fluid(iz, iy, ix, 0), &data.field_cell(iz, iy, ix, 0),
                             parameters, u0);
        engine::conservative(&w.work_fluid(iz, iy, ix, 0), stage_field, parameters, u1);
        kinetic_rhs(w, iz, iy, ix, stage_field, &data.current_kinetic(iz, iy, ix, 0), param, rh);
        engine::advance_conserved_fluid_rk3(
            u0, u1, &flux(iz, iy, ix - stride[2], 0, 0), &flux(iz, iy, ix, 0, 0),
            &flux(iz, iy - stride[1], ix, 1, 0), &flux(iz, iy, ix, 1, 0),
            &flux(iz - stride[0], iy, ix, 2, 0), &flux(iz, iy, ix, 2, 0), rh, spacing, coefficients,
            &w.work_conserved(iz, iy, ix, 0));
        // the same stage for the entropy, written so that a uniform one does not change
        float64& entropy = w.work_entropy(iz, iy, ix, 0);
        entropy += coefficients.initial * (data.electron_entropy(iz, iy, ix, 0) - entropy) +
                   coefficients.increment * w.entropy_increment(iz, iy, ix);
      }
    }
  }
}

/// primitive variables of the work state from work_conserved (needs the work_field_cell magnetic
/// field one cell into the halo)
void recover_primitive(HybridChunk& chunk, Rk3Workspace& w,
                       const engine::FluidParameters& parameters,
                       const engine::GridSpacing&     spacing)
{
  auto       data  = chunk.state();
  const auto range = chunk.cell_range();
  compute_curl_b(range, w, spacing, data.light_speed, chunk.get_stride());

  for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
    for (int iy = range.Lby; iy <= range.Uby; ++iy) {
      for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
        engine::primitive(&w.work_conserved(iz, iy, ix, 0), &w.work_field_cell(iz, iy, ix, 0),
                          &w.curl_b(iz, iy, ix, 0), &data.current_kinetic(iz, iy, ix, 0),
                          w.work_entropy(iz, iy, ix, 0), parameters, &w.work_fluid(iz, iy, ix, 0));
      }
    }
  }
}
} // namespace

void advance_field_fluid(SchemeServices& services, const PushParameters& param)
{
  StageProfile::Scope scope(services.profile(), "field_fluid");
  // MC2 fluxes; edge electric values need two ghost cells for the Lb-1 CT update
  for (auto& chunk : services.chunks()) {
    auto& w = chunk.workspace<StageWorkspace>();
    compute_mc2_flux(w, chunk.state().light_speed, param);
    compute_entropy_increment(chunk, w, param);
    if (param.eta > 0) {
      compute_resistive_terms(chunk, w, param);
    }
  }
  services.exchange_halo({StageWorkspace::halo_edge_electric()});

  // magnetic field (constrained transport)
  for (auto& chunk : services.chunks()) {
    auto  data = chunk.state();
    auto& w    = chunk.workspace<StageWorkspace>();
    w.mc2.advance_magnetic(data.field_staggered, w.work_field_staggered, param.spacing,
                           data.light_speed, param.delt);
  }
  services.exchange_halo({StageWorkspace::halo_work_field_staggered()});

  // fluid
  for (auto& chunk : services.chunks()) {
    auto& w = chunk.workspace<StageWorkspace>();
    magnetic_face_to_cell(chunk, w);
    advance_fluid(chunk, w, param);
  }
  services.exchange_halo({StageWorkspace::halo_work_fluid(), StageWorkspace::halo_work_field_cell(),
                          StageWorkspace::halo_work_entropy()});
}

void advance_field_fluid_rk3(SchemeServices& services, const PushParameters& param,
                             const engine::Rk3Coefficients& coefficients)
{
  StageProfile::Scope scope(services.profile(), "field_fluid");
  // MC2 fluxes; edge electric values need two ghost cells for the Lb-1 CT update
  for (auto& chunk : services.chunks()) {
    auto& w = chunk.workspace<Rk3Workspace>();
    compute_mc2_flux(w, chunk.state().light_speed, param);
    compute_entropy_increment(chunk, w, param);
    if (param.eta > 0) {
      compute_resistive_terms(chunk, w, param);
    }
  }
  services.exchange_halo({StageWorkspace::halo_edge_electric()});

  // magnetic field (RK3 stage of the constrained transport)
  for (auto& chunk : services.chunks()) {
    auto  data = chunk.state();
    auto& w    = chunk.workspace<Rk3Workspace>();
    w.mc2.advance_magnetic_rk3(data.field_staggered, w.work_field_staggered, param.spacing,
                               data.light_speed, param.delt, coefficients);
  }
  services.exchange_halo({StageWorkspace::halo_work_field_staggered()});

  // fluid: the conservative update uses the cell field of the stage, before the new magnetic
  // field is interpolated to the cells
  for (auto& chunk : services.chunks()) {
    auto& w = chunk.workspace<Rk3Workspace>();
    advance_conserved_rk3(chunk, w, coefficients, param);
    magnetic_face_to_cell(chunk, w);
    recover_primitive(chunk, w, param.fluid, param.spacing);
  }
  services.exchange_halo({StageWorkspace::halo_work_fluid(), StageWorkspace::halo_work_field_cell(),
                          StageWorkspace::halo_work_entropy()});
}

void average_work_state(SchemeServices& services)
{
  StageProfile::Scope scope(services.profile(), "average");
  for (auto& chunk : services.chunks()) {
    auto       data  = chunk.state();
    auto&      w     = chunk.workspace<StageWorkspace>();
    const auto range = chunk.cell_range();
    for (int iz = range.Lbz; iz <= range.Ubz; ++iz) {
      for (int iy = range.Lby; iy <= range.Uby; ++iy) {
        for (int ix = range.Lbx; ix <= range.Ubx; ++ix) {
          for (int c = 0; c < num_fluid_components; ++c) {
            w.work_fluid(iz, iy, ix, c) =
                0.5 * (w.work_fluid(iz, iy, ix, c) + data.fluid(iz, iy, ix, c));
          }
          for (int c = 0; c < num_field_components; ++c) {
            w.work_field_cell(iz, iy, ix, c) =
                0.5 * (w.work_field_cell(iz, iy, ix, c) + data.field_cell(iz, iy, ix, c));
          }
          w.work_entropy(iz, iy, ix, 0) =
              0.5 * (w.work_entropy(iz, iy, ix, 0) + data.electron_entropy(iz, iy, ix, 0));
        }
      }
    }
  }
  services.exchange_halo({StageWorkspace::halo_work_fluid(), StageWorkspace::halo_work_field_cell(),
                          StageWorkspace::halo_work_entropy()});
}

void copy_state_to_work(SchemeServices& services)
{
  StageProfile::Scope scope(services.profile(), "copy");
  for (auto& chunk : services.chunks()) {
    auto  data = chunk.state();
    auto& w    = chunk.workspace<StageWorkspace>();
    for (int iz = 0; iz < static_cast<int>(data.fluid.shape()[0]); ++iz) {
      for (int iy = 0; iy < static_cast<int>(data.fluid.shape()[1]); ++iy) {
        for (int ix = 0; ix < static_cast<int>(data.fluid.shape()[2]); ++ix) {
          for (int comp = 0; comp < num_fluid_components; ++comp) {
            w.work_fluid(iz, iy, ix, comp) = data.fluid(iz, iy, ix, comp);
          }
          w.work_entropy(iz, iy, ix, 0) = data.electron_entropy(iz, iy, ix, 0);
          for (int comp = 0; comp < num_field_components; ++comp) {
            w.work_field_cell(iz, iy, ix, comp)      = data.field_cell(iz, iy, ix, comp);
            w.work_field_staggered(iz, iy, ix, comp) = data.field_staggered(iz, iy, ix, comp);
          }
        }
      }
    }
  }
}

void commit_work_to_state(SchemeServices& services)
{
  StageProfile::Scope scope(services.profile(), "copy");
  for (auto& chunk : services.chunks()) {
    auto  data = chunk.state();
    auto& w    = chunk.workspace<StageWorkspace>();
    for (int iz = 0; iz < static_cast<int>(data.fluid.shape()[0]); ++iz) {
      for (int iy = 0; iy < static_cast<int>(data.fluid.shape()[1]); ++iy) {
        for (int ix = 0; ix < static_cast<int>(data.fluid.shape()[2]); ++ix) {
          for (int c = 0; c < num_fluid_components; ++c) {
            data.fluid(iz, iy, ix, c) = w.work_fluid(iz, iy, ix, c);
          }
          data.electron_entropy(iz, iy, ix, 0) = w.work_entropy(iz, iy, ix, 0);
          for (int c = 0; c < num_field_components; ++c) {
            data.field_cell(iz, iy, ix, c)      = w.work_field_cell(iz, iy, ix, c);
            data.field_staggered(iz, iy, ix, c) = w.work_field_staggered(iz, iy, ix, c);
          }
        }
      }
    }
  }
}
} // namespace hybrid::component
