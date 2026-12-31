// -*- C++ -*-
#ifndef _HYBRID_CHUNK_HPP_
#define _HYBRID_CHUNK_HPP_

#include "hybrid.hpp"
#include "hybrid_workspace.hpp"

#include "nix/array_types.hpp"
#include "nix/chunk.hpp"
#include "nix/xtensor/xtensor_particle.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <variant>
#include <vector>

namespace hybrid
{
/// physical-boundary rule of a halo request (see HybridChunk::set_mirror_boundary)
enum class MirrorPolicy {
  Cell,              ///< every component is mirrored about the boundary face
  StaggeredMagnetic, ///< magnetic components of a staggered field; the normal one about its face
  None,              ///< left alone (edge electric field, accumulated moments)
};

///
/// An array whose halo is exchanged, with its BoundaryMode and its physical-boundary rule.
/// Requests are built by the HybridChunk::halo_*() factories (accepted state) and the
/// StageWorkspace::halo_*() factories (scratch of the schemes). Requests sharing a BoundaryMode use
/// the same buffer and must not be exchanged at the same time.
///
struct HaloRequest {
  using Accessor4D = nix::Array4D<float64>& (*)(HybridChunk&);
  using Accessor5D = nix::Array5D<float64>& (*)(HybridChunk&);

  const char*                          name;   ///< tells the arrays apart (e.g. "fluid")
  BoundaryMode                         mode;   ///< exchange mode and buffer
  std::variant<Accessor4D, Accessor5D> array;  ///< the array of a chunk
  MirrorPolicy                         mirror; ///< rule at a non-periodic domain boundary
};

class HybridChunk : public nix::Chunk
{
public:
  struct StateView;
  using base_type    = nix::Chunk;
  using MpiBuffer    = base_type::MpiBuffer;
  using MpiBufferPtr = base_type::MpiBufferPtr;
  using ParticlePtr  = hybrid::ParticlePtr;
  using ParticleVec  = hybrid::ParticleVec;

  ///
  /// Accepted state of a chunk and its geometry: what the diagnostics, the model checks and the
  /// output packers read. The work arrays of the time integration are not part of it.
  ///
  struct StateView {
    int                    boundary_margin;
    int                    Lbx;
    int                    Ubx;
    int                    Lby;
    int                    Uby;
    int                    Lbz;
    int                    Ubz;
    int                    order;
    int                    num_species;
    float64                light_speed;
    float64                adiabatic_index;
    nix::Array4D<float64>& fluid;
    nix::Array4D<float64>& field_cell;
    nix::Array4D<float64>& field_staggered;
    nix::Array4D<float64>& electron_entropy;
    nix::Array5D<float64>& moment_kinetic;
    nix::Array4D<float64>& current_kinetic;
    ParticleVec&           particles;
    MagneticGrid           magnetic_grid;
    nix::Array4D<float64>& history;
    int&                   history_count;
    nix::Array4D<float64>& electric_history;
    int&                   electric_history_count;
  };

  /// values of a cell in history: E and the rate of change of the electron entropy of a step
  static constexpr int num_history_components = 2 * (num_vector_components + 1);

  /// solutions of Ohm's law in electric_history
  static constexpr int num_electric_history = 3;

protected:
  int     order;
  int     num_species;
  float64 light_speed;
  float64 adiabatic_index;

  nix::Array4D<float64> fluid;
  nix::Array4D<float64> field_cell;
  nix::Array4D<float64> field_staggered;
  nix::Array4D<float64> electron_entropy; ///< p/n^gamma of the electron fluid [z, y, x, 1]
  nix::Array5D<float64> moment_kinetic;
  nix::Array4D<float64> current_kinetic;
  ParticleVec           particles;

  MagneticGrid          magnetic_grid; ///< position of the magnetic field in field_staggered
  nix::Array4D<float64> history;       ///< values of the last two steps [z, y, x, c] (ab3 only)
  int                   history_count; ///< number of steps in history

  /// last solutions of Ohm's law before the filter, the newest first [z, y, x, c] (ab3 only); the
  /// next solution starts from their extrapolation
  nix::Array4D<float64> electric_history;
  int                   electric_history_count; ///< number of solutions in electric_history

  std::unique_ptr<Workspace> workspace_; ///< scratch of the time integration (not serialized)

  /// whether the chunk touches a non-periodic domain boundary (dir: 0 = z, 1 = y, 2 = x;
  /// side: -1 = lower, +1 = upper)
  bool is_physical_boundary(int dir, int side) const;

  /// mirror boundary (legacy SymmetricBoundary) for the array of a halo request at every
  /// non-periodic domain boundary of the chunk, following its MirrorPolicy
  void set_mirror_boundary(const HaloRequest& request);

  /// wall at every non-periodic domain boundary of the chunk, on which the ghost layers hold the
  /// state rotated by 180 degrees about an axis in the wall (0 = x, 1 = y, 2 = z): the mirror
  /// boundary, with the components of the velocities and of the fields perpendicular to the axis
  /// reversed. The rotation is a symmetry of the two-fluid equations, so that neither the plasma,
  /// the current nor the magnetic flux crosses the wall. The axis is that of the magnetic field
  /// at the wall; no magnetic flux may cross the wall initially.
  /// Unlike at a perfect conductor, the electric field along the axis is free. Imposing a perfect
  /// conductor instead lets a current into the wall and is unstable with warm electrons.
  /// Fluid plasmas only: particles and their moments are not reflected.
  void set_rotation_boundary(const HaloRequest& request, int axis);

  /// add rot A to the corner magnetic field, for the setup of a divergence-free initial state: the
  /// vector potential [z, y, x, 3] is given at the centers of all cells and ghost cells. The last
  /// layer is left for the halo exchange after the setup.
  void add_corner_magnetic(const nix::Array4D<float64>& potential);

public:
  HybridChunk(Dims3D dims, Bool3D has_dim, int id = 0);

  ~HybridChunk() override = default;

  // movable but not copyable: the workspace is owned by the chunk
  HybridChunk(HybridChunk&&)            = default;
  HybridChunk& operator=(HybridChunk&&) = default;

  /// accepted state and geometry of the chunk, without the work arrays of the time integration
  StateView state();

  int get_order() const;

  int get_num_species() const;

  /// electron entropy of the interior cells from the density and pressure of the electron fluid;
  /// false if a cell has no positive density or no finite nonnegative entropy
  bool initialize_electron_entropy();

  int64_t get_size_byte() const override;

  int pack(void* buffer, int address) override;

  int unpack(void* buffer, int address) override;

  /// allocate the accepted state (zero-filled); the workspace is attached separately
  void allocate();

  /// attach the scratch storage of the time integration, replacing any previous one
  void set_workspace(std::unique_ptr<Workspace> workspace);

  bool has_workspace() const;

  /// the attached workspace as W; std::logic_error without one or with another type
  template <typename W>
  W& workspace()
  {
    auto* result = dynamic_cast<W*>(workspace_.get());
    if (result == nullptr) {
      throw std::logic_error(workspace_ ? "HybridChunk has a workspace of another type"
                                        : "HybridChunk has no workspace");
    }
    return *result;
  }

  /// interior cells of the chunk
  CellRange cell_range() const
  {
    return {Lbz, Ubz, Lby, Uby, Lbx, Ubx};
  }

  /// whether the chunk touches a non-periodic domain boundary on any side
  bool has_physical_boundary() const;

  ///
  /// interior cells in which Ohm's law is solved; all by default. A chunk that prescribes the
  /// electric field of a layer of cells next to a domain boundary (in set_boundary_halo()) must
  /// leave them out, since they do not satisfy Ohm's law.
  ///
  virtual CellRange get_ohm_range() const
  {
    return cell_range();
  }

  /// the cells that hold values: the interior and the ghost cells along each dimension with extent.
  /// The ghost layers along a dimension without extent are never set, and nothing may read them.
  CellRange cell_range_with_ghost() const
  {
    const auto stride = get_stride();
    const int  nz     = stride[0] * boundary_margin;
    const int  ny     = stride[1] * boundary_margin;
    const int  nx     = stride[2] * boundary_margin;
    return {Lbz - nz, Ubz + nz, Lby - ny, Uby + ny, Lbx - nx, Ubx + nx};
  }

  /// neighbor offset along z, y, x: 1, or 0 along a dimension without extent, where a cell is its
  /// own neighbor
  std::array<int, 3> get_stride() const
  {
    return {has_zdim() ? 1 : 0, has_ydim() ? 1 : 0, has_xdim() ? 1 : 0};
  }

  /// new buffers for every exchange mode
  void create_mpi_buffers();
  /// set the message sizes for the current cells and species
  void allocate_mpi_buffers();

  bool exchanges_idle() const;

  void boundary_pack(nix::Array4D<float64>& array, BoundaryMode mode);

  void boundary_unpack(nix::Array4D<float64>& array, BoundaryMode mode);

  void boundary_begin(nix::Array4D<float64>& array, BoundaryMode mode);

  void boundary_end(nix::Array4D<float64>& array, BoundaryMode mode);

  void boundary_pack(nix::Array5D<float64>& array, BoundaryMode mode);

  void boundary_unpack(nix::Array5D<float64>& array, BoundaryMode mode);

  void boundary_begin(nix::Array5D<float64>& array, BoundaryMode mode);

  void boundary_end(nix::Array5D<float64>& array, BoundaryMode mode);

  void particle_boundary_pack();

  void particle_boundary_unpack();

  void particle_boundary_begin();

  void particle_boundary_end();
  /// wait for the messages of the particles before particle_boundary_end()
  void particle_boundary_wait();

  bool particle_boundary_probe(bool wait = true);

  void halo_pack(const HaloRequest& request);

  void halo_begin(const HaloRequest& request);

  void halo_end(const HaloRequest& request);
  /// wait for the messages of an exchange before halo_end()
  void halo_wait(const HaloRequest& request);

  /// unpack, then the physical boundary and, except after an accumulation, the copies along the
  /// dimensions without extent
  void halo_unpack(const HaloRequest& request);

  /// physical boundary condition for the array of a halo request, applied after its exchange;
  /// the default does nothing (periodic domain)
  virtual void set_boundary_halo(const HaloRequest& request);

  /// boundary condition for the particles that crossed a non-periodic domain boundary, called once
  /// per step after the final push and before the particles move to other chunks. The particles
  /// still outside of the domain afterwards are removed; the default does nothing.
  virtual void set_boundary_particle(ParticleVec& particles);

  /// add new particles, called after set_boundary_particle(); the default does nothing
  virtual void inject_particle(ParticleVec& particles);

  //
  // Halo requests of the chunk arrays
  //

  static HaloRequest halo_fluid();            ///< fluid (BoundaryCopy10)
  static HaloRequest halo_field_cell();       ///< field_cell (BoundaryCopy6)
  static HaloRequest halo_field_staggered();  ///< field_staggered (BoundaryCopy6)
  static HaloRequest halo_electron_entropy(); ///< electron_entropy (BoundaryCopy1)
  static HaloRequest halo_moment();           ///< moment_kinetic (BoundaryMomentCopy)
  static HaloRequest halo_moment_accum();     ///< moment_kinetic (BoundaryMomentAccum)

  void prepare_particle_migration();

  void reset_load() override;

  void setup(nix::json& config) override;
};
} // namespace hybrid

#endif
