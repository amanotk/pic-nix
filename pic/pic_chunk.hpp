// -*- C++ -*-
#ifndef _PIC_CHUNK_HPP_
#define _PIC_CHUNK_HPP_

#include "nix/array_types.hpp"
#include "pic.hpp"

#include "nix/chunk.hpp"

///
/// @brief Chunk for 3D PIC Simulations
///
class PicChunk : public nix::Chunk
{
public:
  struct DataContainer; // forward declaration
  using this_type    = PicChunk;
  using base_type    = nix::Chunk;
  using data_type    = DataContainer;
  using MpiBuffer    = base_type::MpiBuffer;
  using MpiBufferPtr = base_type::MpiBufferPtr;

  /// @brief internal data struct
  struct DataContainer {
    int&     boundary_margin;
    int&     Lbx;
    int&     Ubx;
    int&     Lby;
    int&     Uby;
    int&     Lbz;
    int&     Ubz;
    int&     Ns;
    float64& cc;
    float64& delx;
    float64& dely;
    float64& delz;
    float64 (&xlim)[3];
    float64 (&ylim)[3];
    float64 (&zlim)[3];
    std::vector<float64>&  load;
    nix::Array3D<float64>& phi;
    nix::Array4D<float64>& uf;
    nix::Array4D<float64>& uj;
    nix::Array5D<float64>& um;
    nix::Array5D<float64>& ff;
    ParticleVec&           up;
    json&                  option;
  };

  /// @brief return internal data struct
  DataContainer get_internal_data()
  {
    // clang-format off
    return {boundary_margin,
            Lbx,
            Ubx,
            Lby,
            Uby,
            Lbz,
            Ubz,
            Ns,
            cc,
            delx,
            dely,
            delz,
            xlim,
            ylim,
            zlim,
            load,
            phi,
            uf,
            uj,
            um,
            ff,
            up,
            option};
    // clang-format on
  }

protected:
  int order;     ///< order of shape function
  int dimension; ///< dimension of the simulation

  int                   Ns;  ///< number of particle species
  float64               cc;  ///< speed of light
  nix::Array3D<float64> phi; ///< electrostatic potential
  nix::Array4D<float64> uf;  ///< electromagnetic field
  nix::Array4D<float64> uj;  ///< current density
  nix::Array5D<float64> um;  ///< particle moment
  nix::Array5D<float64> ff;  ///< electric field for Friedmann filter
  ParticleVec           up;  ///< list of particles

public:
  PicChunk(nix::Dims3D dims, nix::Bool3D has_dim, int id = 0);

  virtual ~PicChunk() override = default;

  virtual int64_t get_size_byte() const override;

  virtual int get_order() const;

  virtual int pack(void* buffer, int address) override;

  virtual int unpack(void* buffer, int address) override;

  virtual void allocate();

  virtual void allocate_mpi_buffers();

  virtual void reset_load() override;
  virtual void setup(json& config) override;

  virtual void init_friedman();

  virtual bool set_boundary_probe(int mode = 0, bool wait = true) override;

  virtual void set_boundary_pack(int mode = 0) override;

  virtual void set_boundary_unpack(int mode = 0) override;

  virtual void set_boundary_begin(int mode = 0) override;

  virtual void set_boundary_end(int mode = 0) override;

  virtual void get_energy(float64& efd, float64& bfd, float64 particle[]);

  virtual void get_diverror(float64& efd, float64& bfd, int64& ecount, int64& bcount);

  virtual void sort_particle(ParticleVec& particle);

  virtual void set_boundary_field(int mode);

  virtual void set_boundary_particle(ParticleVec& particle);

  virtual void inject_particle(ParticleVec& particle);

  virtual void push_position(float64 delt);

  virtual void push_velocity(float64 delt);

  /// electric and magnetic field eb [index.size(), 6] that will accelerate the particles index of a
  /// species in the next step of size delt: E, and B advanced by delt/2 to the time of E
  virtual void gather_field(int species, const std::vector<int>& index, float64 delt, float64* eb);

  virtual void deposit_current(float64 delt);

  virtual void deposit_moment();

  virtual void push_efd(float64 delt);

  virtual void push_bfd(float64 delt);

  virtual void compute_efield_poisson();
};

#endif
