// -*- C++ -*-
#ifndef _PIC_APPLICATION_HPP_
#define _PIC_APPLICATION_HPP_

#include "nix/application.hpp"

#include "nix/array_types.hpp"
#include "pic.hpp"
#include "pic_performance.hpp"

#include "elliptic/elliptic.hpp"

#include <memory>
#include <vector>

class PicChunk;

namespace elliptic
{
class Solver;
} // namespace elliptic

///
/// @brief PIC Application Interface
///
class PicApplicationInterface : public nix::Application::Interface
{
public:
  virtual PtrChunk create_chunk(nix::Dims3D dims, nix::Bool3D has_dim, int id) = 0;

  virtual int get_num_species();

  virtual void calculate_moment();

  /// electromagnetic field at particles of a chunk, for the tracker (see PicChunk::gather_field)
  virtual void gather_field(PicChunk& chunk, int species, const std::vector<int>& index,
                            float64* eb);
};

///
/// @brief Application for 3D PIC Simulations
///
class PicApplication : public nix::Application
{
public:
  using this_type  = PicApplication;
  using base_type  = nix::Application;
  using MpiCommVec = nix::FixedArray4D<MPI_Comm, NumBoundaryMode, 3, 3, 3>;

  using PtrPoissonSolver    = std::unique_ptr<elliptic::Solver>;
  using PtrPoissonInterface = std::shared_ptr<elliptic::SolverInterface>;

  PicApplication(int argc, char** argv, PtrInterface interface);

  virtual ~PicApplication() override = default;

protected:
  friend class PicApplicationInterface;

  int                  Ns;             ///< number of species
  int                  momstep;        ///< step at which moment quantities are cached
  MpiCommVec           mpicommvec;     ///< MPI Communicators
  PtrPoissonSolver     solver;         ///< Poisson solver
  std::vector<float64> qm_per_species; ///< per-species q/m extracted at setup_chunks
  PicPerformance       performance;    ///< sampled push performance profiler

  virtual PtrPoissonInterface create_poisson_interface();

  virtual int get_num_species() const;

  virtual void calculate_moment();

  virtual void initialize(int argc, char** argv) override;

  virtual void initialize_diagnostic() override;

  virtual void set_chunk_communicator();

  virtual void setup_chunks() override;

  virtual void setup_chunks_init() override;

  virtual bool rebalance() override;

  virtual void finalize() override;

  virtual std::string get_basedir() override;

  virtual json to_json() override;

  virtual bool from_json(json& state) override;

  virtual void push() override;

  virtual void push_openmp_multiple();

  virtual void push_openmp_funneled();

  void complete_boundaries_funneled(int mode, PicPerformance::Operation operation);

  virtual void calculate_moment_openmp();

  virtual void update_poisson_efield();

  virtual void exchange_phi_boundaries();

  virtual void exchange_emf_boundaries();
};

#endif
