// -*- C++ -*-
#include "workspace.hpp"

namespace hybrid
{
namespace
{
using Array4D = nix::Array4D<float64>;
using Array5D = nix::Array5D<float64>;

StageWorkspace& stage(HybridChunk& chunk)
{
  return chunk.workspace<StageWorkspace>();
}
} // namespace

HaloRequest StageWorkspace::halo_phase_cell()
{
  return {"phase_cell", BoundaryCopy9,
          HaloRequest::Accessor5D{[](HybridChunk& c) -> Array5D& { return stage(c).phase_cell; }},
          MirrorPolicy::Cell};
}

HaloRequest StageWorkspace::halo_edge_electric()
{
  return {"edge_electric", BoundaryCopy6, HaloRequest::Accessor4D{[](HybridChunk& c) -> Array4D& {
            return stage(c).mc2.edge_electric;
          }},
          MirrorPolicy::None};
}

HaloRequest StageWorkspace::halo_ohm_moment()
{
  return {"ohm_moment", BoundaryCopy10,
          HaloRequest::Accessor4D{[](HybridChunk& c) -> Array4D& { return stage(c).ohm.moment; }},
          MirrorPolicy::Cell};
}

HaloRequest StageWorkspace::halo_work_fluid()
{
  return {"work_fluid", BoundaryCopy10,
          HaloRequest::Accessor4D{[](HybridChunk& c) -> Array4D& { return stage(c).work_fluid; }},
          MirrorPolicy::Cell};
}

HaloRequest StageWorkspace::halo_work_field_cell()
{
  return {"work_field_cell", BoundaryCopy6, HaloRequest::Accessor4D{[](HybridChunk& c) -> Array4D& {
            return stage(c).work_field_cell;
          }},
          MirrorPolicy::Cell};
}

HaloRequest StageWorkspace::halo_ohm_electric()
{
  // the electric field of one layer at the faces; the boundary condition is that of work_field_cell
  auto request = halo_work_field_cell();
  request.mode = BoundaryFace3;
  return request;
}

HaloRequest StageWorkspace::halo_faraday_electric()
{
  return {
      "faraday_electric", BoundaryCopy6,
      HaloRequest::Accessor4D{[](HybridChunk& c) -> Array4D& { return stage(c).work_field_cell; }},
      MirrorPolicy::None};
}

HaloRequest StageWorkspace::halo_push_field()
{
  return {"push_field", BoundaryCopy6,
          HaloRequest::Accessor4D{[](HybridChunk& c) -> Array4D& { return stage(c).push_field; }},
          MirrorPolicy::Cell};
}

HaloRequest StageWorkspace::halo_work_entropy()
{
  return {"work_entropy", BoundaryCopy1,
          HaloRequest::Accessor4D{[](HybridChunk& c) -> Array4D& { return stage(c).work_entropy; }},
          MirrorPolicy::Cell};
}

HaloRequest StageWorkspace::halo_work_field_staggered()
{
  return {"work_field_staggered", BoundaryCopy6,
          HaloRequest::Accessor4D{
              [](HybridChunk& c) -> Array4D& { return stage(c).work_field_staggered; }},
          MirrorPolicy::StaggeredMagnetic};
}
} // namespace hybrid
