// -*- C++ -*-
#include "field_fluid.hpp"

#include "workspace.hpp"

#include "engine/mc2.hpp"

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

/// MC2 fluid fluxes at faces and HLL electric fields at edges from the work state
void compute_mc2_flux(HybridChunk& chunk, StageWorkspace& w, float64 delt,
                      const engine::FluidParameters& parameters)
{
  w.mc2.compute_face_fluxes(w.work_fluid, w.work_field_cell, w.work_field_staggered, delt,
                            parameters);
  w.mc2.compute_edge_electric(chunk.state().light_speed);
}

/// constrained-transport update of the staggered magnetic field (needs the edge electric halo)
void advance_magnetic(HybridChunk& chunk, StageWorkspace& w, float64 delt,
                      const engine::GridSpacing& spacing)
{
  auto data = chunk.state();
  w.mc2.advance_magnetic(data.field_staggered, w.work_field_staggered, spacing, data.light_speed,
                         delt);
}

/// RK3 stage of the constrained-transport update of the staggered magnetic field (needs the
/// edge electric halo)
void advance_magnetic_rk3(HybridChunk& chunk, StageWorkspace& w, float64 delt,
                          const engine::GridSpacing&     spacing,
                          const engine::Rk3Coefficients& coefficients)
{
  auto data = chunk.state();
  w.mc2.advance_magnetic_rk3(data.field_staggered, w.work_field_staggered, spacing,
                             data.light_speed, delt, coefficients);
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
            field_component::magnetic_x,
            w.work_field_staggered(iz, iy, ix, field_component::magnetic_x),
            w.work_field_staggered(iz, iy, ix - sx, field_component::magnetic_x));
        w.work_field_cell(iz, iy, ix, field_component::magnetic_y) = engine::magnetic_face_to_cell(
            field_component::magnetic_y,
            w.work_field_staggered(iz, iy, ix, field_component::magnetic_y),
            w.work_field_staggered(iz, iy - sy, ix, field_component::magnetic_y));
        w.work_field_cell(iz, iy, ix, field_component::magnetic_z) = engine::magnetic_face_to_cell(
            field_component::magnetic_z,
            w.work_field_staggered(iz, iy, ix, field_component::magnetic_z),
            w.work_field_staggered(iz - sz, iy, ix, field_component::magnetic_z));
      }
    }
  }
}

/// advance the fluid from the accepted state with the MC2 fluxes
void advance_fluid(HybridChunk& chunk, StageWorkspace& w, float64 delt,
                   const engine::FluidParameters& parameters, const engine::GridSpacing& spacing,
                   const engine::FluxSpacing& flux_spacing)
{
  auto       data   = chunk.state();
  const auto range  = chunk.cell_range();
  const auto stride = chunk.get_stride();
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
        engine::fluid_rhs(delt, field, current, parameters, rh);
        engine::advance_conserved_fluid(
            uc, &flux(iz, iy, ix - stride[2], 0, 0), &flux(iz, iy, ix, 0, 0),
            &flux(iz, iy - stride[1], ix, 1, 0), &flux(iz, iy, ix, 1, 0),
            &flux(iz - stride[0], iy, ix, 2, 0), &flux(iz, iy, ix, 2, 0), rh, flux_spacing, vc);
        engine::primitive(vc, field, &w.curl_b(iz, iy, ix, 0), current, parameters,
                          &w.work_fluid(iz, iy, ix, 0));
      }
    }
  }
}

/// RK3 stage of the conservative fluid update into work_conserved; it uses the cell-centered
/// field of the stage, so it must run before magnetic_face_to_cell()
void advance_conserved_rk3(HybridChunk& chunk, Rk3Workspace& w, float64 delt,
                           const engine::Rk3Coefficients& coefficients,
                           const engine::FluidParameters& parameters,
                           const engine::FluxSpacing&     flux_spacing)
{
  auto       data   = chunk.state();
  const auto range  = chunk.cell_range();
  auto&      flux   = w.mc2.fluid_flux;
  const auto stride = chunk.get_stride();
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
        engine::fluid_rhs(delt, stage_field, &data.current_kinetic(iz, iy, ix, 0), parameters, rh);
        engine::advance_conserved_fluid_rk3(
            u0, u1, &flux(iz, iy, ix - stride[2], 0, 0), &flux(iz, iy, ix, 0, 0),
            &flux(iz, iy - stride[1], ix, 1, 0), &flux(iz, iy, ix, 1, 0),
            &flux(iz - stride[0], iy, ix, 2, 0), &flux(iz, iy, ix, 2, 0), rh, flux_spacing,
            coefficients, &w.work_conserved(iz, iy, ix, 0));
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
                          parameters, &w.work_fluid(iz, iy, ix, 0));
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
    compute_mc2_flux(chunk, chunk.workspace<StageWorkspace>(), param.delt, param.fluid);
  }
  services.exchange_halo({StageWorkspace::halo_edge_electric()});

  // magnetic field
  for (auto& chunk : services.chunks()) {
    advance_magnetic(chunk, chunk.workspace<StageWorkspace>(), param.delt, param.grid_spacing);
  }
  services.exchange_halo({StageWorkspace::halo_work_field_staggered()});

  // fluid
  for (auto& chunk : services.chunks()) {
    auto& w = chunk.workspace<StageWorkspace>();
    magnetic_face_to_cell(chunk, w);
    advance_fluid(chunk, w, param.delt, param.fluid, param.grid_spacing, param.flux_spacing);
  }
  services.exchange_halo(
      {StageWorkspace::halo_work_fluid(), StageWorkspace::halo_work_field_cell()});
}

void advance_field_fluid_rk3(SchemeServices& services, const PushParameters& param,
                             const engine::Rk3Coefficients& coefficients)
{
  StageProfile::Scope scope(services.profile(), "field_fluid");
  // MC2 fluxes; edge electric values need two ghost cells for the Lb-1 CT update
  for (auto& chunk : services.chunks()) {
    compute_mc2_flux(chunk, chunk.workspace<Rk3Workspace>(), param.delt, param.fluid);
  }
  services.exchange_halo({StageWorkspace::halo_edge_electric()});

  // magnetic field
  for (auto& chunk : services.chunks()) {
    advance_magnetic_rk3(chunk, chunk.workspace<Rk3Workspace>(), param.delt, param.grid_spacing,
                         coefficients);
  }
  services.exchange_halo({StageWorkspace::halo_work_field_staggered()});

  // fluid: the conservative update uses the cell field of the stage, before the new magnetic
  // field is interpolated to the cells
  for (auto& chunk : services.chunks()) {
    auto& w = chunk.workspace<Rk3Workspace>();
    advance_conserved_rk3(chunk, w, param.delt, coefficients, param.fluid, param.flux_spacing);
    magnetic_face_to_cell(chunk, w);
    recover_primitive(chunk, w, param.fluid, param.grid_spacing);
  }
  services.exchange_halo(
      {StageWorkspace::halo_work_fluid(), StageWorkspace::halo_work_field_cell()});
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
        }
      }
    }
  }
  services.exchange_halo(
      {StageWorkspace::halo_work_fluid(), StageWorkspace::halo_work_field_cell()});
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
