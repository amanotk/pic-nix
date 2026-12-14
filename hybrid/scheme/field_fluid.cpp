// -*- C++ -*-
#include "field_fluid.hpp"

namespace hybrid::component
{
void advance_field_fluid(SchemeServices& services, const PushParameters& param)
{
  StageProfile::Scope scope(services.profile(), "field_fluid");
  // MC2 fluxes; edge electric values need two ghost cells for the Lb-1 CT update
  for (auto& chunk : services.chunks()) {
    chunk.compute_mc2_flux(param.delt, param.fluid);
  }
  services.exchange_halo({HybridChunk::halo_edge_electric()});

  // magnetic field
  for (auto& chunk : services.chunks()) {
    chunk.advance_magnetic(param.delt, param.grid_spacing);
  }
  services.exchange_halo({HybridChunk::halo_work_field_staggered()});

  // fluid
  for (auto& chunk : services.chunks()) {
    chunk.magnetic_face_to_cell();
    chunk.advance_fluid(param.delt, param.fluid, param.grid_spacing, param.flux_spacing);
  }
  services.exchange_halo({HybridChunk::halo_work_fluid(), HybridChunk::halo_work_field_cell()});
}

void advance_field_fluid_rk3(SchemeServices& services, const PushParameters& param,
                             const engine::Rk3Coefficients& coefficients)
{
  StageProfile::Scope scope(services.profile(), "field_fluid");
  // MC2 fluxes; edge electric values need two ghost cells for the Lb-1 CT update
  for (auto& chunk : services.chunks()) {
    chunk.compute_mc2_flux(param.delt, param.fluid);
  }
  services.exchange_halo({HybridChunk::halo_edge_electric()});

  // magnetic field
  for (auto& chunk : services.chunks()) {
    chunk.advance_magnetic_rk3(param.delt, param.grid_spacing, coefficients);
  }
  services.exchange_halo({HybridChunk::halo_work_field_staggered()});

  // fluid: the conservative update uses the cell field of the stage, before the new magnetic
  // field is interpolated to the cells
  for (auto& chunk : services.chunks()) {
    chunk.advance_conserved_rk3(param.delt, coefficients, param.fluid, param.flux_spacing);
    chunk.magnetic_face_to_cell();
    chunk.recover_primitive(param.fluid, param.grid_spacing);
  }
  services.exchange_halo({HybridChunk::halo_work_fluid(), HybridChunk::halo_work_field_cell()});
}

void average_work_state(SchemeServices& services)
{
  StageProfile::Scope scope(services.profile(), "average");
  for (auto& chunk : services.chunks()) {
    chunk.average_work_state();
  }
  services.exchange_halo({HybridChunk::halo_work_fluid(), HybridChunk::halo_work_field_cell()});
}

void copy_state_to_work(SchemeServices& services)
{
  StageProfile::Scope scope(services.profile(), "copy");
  for (auto& chunk : services.chunks()) {
    chunk.copy_state_to_work();
  }
}

void commit_work_to_state(SchemeServices& services)
{
  StageProfile::Scope scope(services.profile(), "copy");
  for (auto& chunk : services.chunks()) {
    chunk.commit_work_to_state();
  }
}
} // namespace hybrid::component
