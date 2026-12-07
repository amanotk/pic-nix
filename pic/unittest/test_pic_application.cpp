// -*- C++ -*-

#include "argparser.hpp"
#include "nix/random.hpp"
#include "pic_application.hpp"
#include "pic_chunk.hpp"
#include "pic_diag.hpp"
#include "test_parallel.hpp"

#include <catch2/catch_test_macros.hpp>

#include <mpi.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <system_error>
#include <vector>

float64 compute_kappa_component(float64 k, float64 h);
float64 analytic_source(float64 kz, float64 ky, float64 kx, float64 z, float64 y, float64 x);
float64 analytic_solution(float64 kz, float64 ky, float64 kx, float64 kappa2_sum, float64 z,
                          float64 y, float64 x);

struct GridConfig {
  int nx;
  int ny;
  int nz;
  int cx;
  int cy;
  int cz;
};

struct CliArgs {
  std::vector<std::string> args;
  std::vector<const char*> argv;

  int argc() const
  {
    return static_cast<int>(argv.size());
  }

  char** cargv()
  {
    return const_cast<char**>(argv.data());
  }
};

class TestApplication : public PicApplication
{
public:
  using PicApplication::PicApplication;

  void initialize_for_test(int argc, char** argv)
  {
    PicApplication::initialize(argc, argv);
    PicApplication::setup_chunks();
  }

  void update_poisson_efield_from_analytic(int mz, int my, int mx)
  {
    auto              app_data    = PicApplication::get_internal_data();
    const nix::Dims3D global_dims = {app_data.ndims[0], app_data.ndims[1], app_data.ndims[2]};
    for (auto& chunk : app_data.chunkvec) {
      auto* pic_chunk = dynamic_cast<PicChunk*>(chunk.get());
      REQUIRE(pic_chunk != nullptr);
      populate_chunk_source(*pic_chunk, global_dims, mz, my, mx);
    }
    PicApplication::update_poisson_efield();
  }

  void update_poisson_efield_from_particle()
  {
    PicApplication::calculate_moment();
    populate_rho_from_moment();
    PicApplication::update_poisson_efield();
  }

  void push()
  {
    PicApplication::push();
  }

  void complete_boundaries_for_test(std::vector<PtrChunk> chunks)
  {
    chunkvec.resize(0);
    for (auto& chunk : chunks) {
      chunkvec.push_back(std::move(chunk));
    }
    PicApplication::complete_boundaries_funneled(BoundaryCur,
                                                 PicPerformance::Operation::CurrentPoll);
  }

  void require_poisson_error_below(int mz, int my, int mx, float64 tol)
  {
    const float64 rms_err = compute_poisson_error(mz, my, mx);
    REQUIRE(rms_err < tol);
  }

  void require_divergence_error_below(float64 tol)
  {
    const float64 err = compute_divergence_error();
    std::cout << "Divergence error (RMS of div(E)): " << err << std::endl;
    REQUIRE(err < tol);
  }

  void finalize_for_test()
  {
    PicApplication::finalize();
  }

  int stop_step = 1; ///< stop once this step is reached

protected:
  float64 get_available_etime() override
  {
    if (curstep >= stop_step) {
      return -1.0;
    }
    return std::numeric_limits<float64>::max();
  }

private:
  void exchange_phi_boundaries()
  {
    const auto& chunkvec = this->get_internal_data().chunkvec;
    for (auto& chunk_ptr : chunkvec) {
      auto* chunk = dynamic_cast<PicChunk*>(chunk_ptr.get());
      REQUIRE(chunk != nullptr);
      chunk->set_boundary_pack(BoundaryPhi);
      chunk->set_boundary_begin(BoundaryPhi);
    }
    for (auto& chunk_ptr : chunkvec) {
      auto* chunk = dynamic_cast<PicChunk*>(chunk_ptr.get());
      REQUIRE(chunk != nullptr);
      chunk->set_boundary_end(BoundaryPhi);
      chunk->set_boundary_unpack(BoundaryPhi);
    }
  }

  void exchange_emf_boundaries()
  {
    const auto& chunkvec = this->get_internal_data().chunkvec;
    for (auto& chunk_ptr : chunkvec) {
      auto* chunk = dynamic_cast<PicChunk*>(chunk_ptr.get());
      REQUIRE(chunk != nullptr);
      chunk->set_boundary_pack(BoundaryEmf);
      chunk->set_boundary_begin(BoundaryEmf);
    }
    for (auto& chunk_ptr : chunkvec) {
      auto* chunk = dynamic_cast<PicChunk*>(chunk_ptr.get());
      REQUIRE(chunk != nullptr);
      chunk->set_boundary_end(BoundaryEmf);
      chunk->set_boundary_unpack(BoundaryEmf);
    }
  }

  float64 compute_divergence_error()
  {
    const auto& chunkvec     = this->get_internal_data().chunkvec;
    float64     local_efd    = 0.0;
    float64     local_bfd    = 0.0;
    int64       local_ecount = 0;
    int64       local_bcount = 0;

    for (auto& chunk_ptr : chunkvec) {
      auto* chunk = dynamic_cast<PicChunk*>(chunk_ptr.get());
      REQUIRE(chunk != nullptr);
      auto data = chunk->get_internal_data();

      float64 efd    = 0.0;
      float64 bfd    = 0.0;
      int64   ecount = 0;
      int64   bcount = 0;
      chunk->get_diverror(efd, bfd, ecount, bcount);
      local_efd += efd;
      local_bfd += bfd;
      local_ecount += ecount;
      local_bcount += bcount;
    }

    float64 global_efd    = 0.0;
    float64 global_bfd    = 0.0;
    int64   global_ecount = 0;
    int64   global_bcount = 0;
    MPI_Allreduce(&local_efd, &global_efd, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&local_bfd, &global_bfd, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&local_ecount, &global_ecount, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&local_bcount, &global_bcount, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);

    float64 rms_efd = std::sqrt(global_efd / static_cast<float64>(global_ecount));
    float64 rms_bfd = std::sqrt(global_bfd / static_cast<float64>(global_bcount));

    // check only div(E) error here
    REQUIRE(global_ecount > 0);
    REQUIRE(global_bcount > 0);
    return rms_efd;
  }

  void compute_efield_from_potential()
  {
    const auto& chunkvec = this->get_internal_data().chunkvec;

    // exchange phi boundaries to ensure proper stencil
    exchange_phi_boundaries();

    for (auto& chunk_ptr : chunkvec) {
      auto* chunk = dynamic_cast<PicChunk*>(chunk_ptr.get());
      REQUIRE(chunk != nullptr);
      auto data = chunk->get_internal_data();

      const float64 rdx = 1.0 / data.delx;
      const float64 rdy = 1.0 / data.dely;
      const float64 rdz = 1.0 / data.delz;

      // Calculate E = -grad(phi)
      for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
        for (int iy = data.Lby; iy <= data.Uby; ++iy) {
          for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
            data.uf(iz, iy, ix, 0) = -(data.phi(iz, iy, ix) - data.phi(iz, iy, ix - 1)) * rdx;
            data.uf(iz, iy, ix, 1) = -(data.phi(iz, iy, ix) - data.phi(iz, iy - 1, ix)) * rdy;
            data.uf(iz, iy, ix, 2) = -(data.phi(iz, iy, ix) - data.phi(iz - 1, iy, ix)) * rdz;
          }
        }
      }
    }

    // exchange E field boundaries
    exchange_emf_boundaries();
  }

  void populate_rho_from_moment()
  {
    auto app_data = this->get_internal_data();
    for (auto& chunk_ptr : app_data.chunkvec) {
      auto* chunk = dynamic_cast<PicChunk*>(chunk_ptr.get());
      REQUIRE(chunk != nullptr);
      auto data = chunk->get_internal_data();

      data.uj.fill(0.0);
      for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
        for (int iy = data.Lby; iy <= data.Uby; ++iy) {
          for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
            float64 rho = 0.0;
            for (int is = 0; is < data.Ns; ++is) {
              const float64 q_over_m = data.up[is]->q / data.up[is]->m;
              rho += data.um(iz, iy, ix, is, 0) * q_over_m;
            }
            data.uj(iz, iy, ix, 0) = rho;
          }
        }
      }
    }
  }

  void populate_chunk_source(PicChunk& chunk, const nix::Dims3D& global_dims, int mz, int my,
                             int mx)
  {
    auto data   = chunk.get_internal_data();
    auto offset = chunk.get_offset();

    const float64 lx = static_cast<float64>(global_dims[2]) * data.delx;
    const float64 ly = static_cast<float64>(global_dims[1]) * data.dely;
    const float64 lz = static_cast<float64>(global_dims[0]) * data.delz;
    const float64 kz = static_cast<float64>(mz) * nix::math::pi2 / lz;
    const float64 ky = static_cast<float64>(my) * nix::math::pi2 / ly;
    const float64 kx = static_cast<float64>(mx) * nix::math::pi2 / lx;

    for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
      for (int iy = data.Lby; iy <= data.Uby; ++iy) {
        for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
          const int     gz       = offset[0] + (iz - data.Lbz);
          const int     gy       = offset[1] + (iy - data.Lby);
          const int     gx       = offset[2] + (ix - data.Lbx);
          const float64 z        = static_cast<float64>(gz) * data.delz;
          const float64 y        = static_cast<float64>(gy) * data.dely;
          const float64 x        = static_cast<float64>(gx) * data.delx;
          data.uj(iz, iy, ix, 0) = analytic_source(kz, ky, kx, z, y, x);
          data.phi(iz, iy, ix)   = 0.0;
        }
      }
    }
  }

  float64 compute_poisson_error(int mz, int my, int mx)
  {
    auto              app_data    = PicApplication::get_internal_data();
    const nix::Dims3D global_dims = {app_data.ndims[0], app_data.ndims[1], app_data.ndims[2]};

    float64 local_sum = 0.0;
    int     local_cnt = 0;

    for (auto& base_chunk : app_data.chunkvec) {
      auto* chunk = dynamic_cast<PicChunk*>(base_chunk.get());
      REQUIRE(chunk != nullptr);
      auto data   = chunk->get_internal_data();
      auto offset = chunk->get_offset();

      const float64 lx     = static_cast<float64>(global_dims[2]) * data.delx;
      const float64 ly     = static_cast<float64>(global_dims[1]) * data.dely;
      const float64 lz     = static_cast<float64>(global_dims[0]) * data.delz;
      const float64 kz     = static_cast<float64>(mz) * nix::math::pi2 / lz;
      const float64 ky     = static_cast<float64>(my) * nix::math::pi2 / ly;
      const float64 kx     = static_cast<float64>(mx) * nix::math::pi2 / lx;
      const float64 kappax = compute_kappa_component(kx, data.delx);
      const float64 kappay = compute_kappa_component(ky, data.dely);
      const float64 kappaz = compute_kappa_component(kz, data.delz);
      const float64 kappa2_sum =
          kappax * kappax + kappay * kappay + kappaz * kappaz + static_cast<float64>(1.0e-32);

      for (int iz = data.Lbz; iz <= data.Ubz; ++iz) {
        for (int iy = data.Lby; iy <= data.Uby; ++iy) {
          for (int ix = data.Lbx; ix <= data.Ubx; ++ix) {
            const int     gz       = offset[0] + (iz - data.Lbz);
            const int     gy       = offset[1] + (iy - data.Lby);
            const int     gx       = offset[2] + (ix - data.Lbx);
            const float64 z        = static_cast<float64>(gz) * data.delz;
            const float64 y        = static_cast<float64>(gy) * data.dely;
            const float64 x        = static_cast<float64>(gx) * data.delx;
            const float64 expected = analytic_solution(kz, ky, kx, kappa2_sum, z, y, x);
            const float64 diff     = data.phi(iz, iy, ix) - expected;
            local_sum += diff * diff;
            ++local_cnt;
          }
        }
      }
    }

    float64 global_sum = 0.0;
    int     global_cnt = 0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&local_cnt, &global_cnt, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    return std::sqrt(global_sum / static_cast<float64>(global_cnt));
  }
};

class TestChunk : public PicChunk
{
public:
  using PicChunk::PicChunk;

  void setup(json& config) override
  {
    PicChunk::setup(config);

    float64 delt;
    float64 delh;

    Ns   = config["Ns"].get<int>();
    cc   = config["cc"].get<float64>();
    delt = config["delt"].get<float64>();
    delh = config["delh"].get<float64>();

    // set grid size and coordinate
    set_coordinate(delh, delh, delh);

    // initialize field
    {
      float64 Ex = config["Ex"].get<float64>();
      float64 Ey = config["Ey"].get<float64>();
      float64 Ez = config["Ez"].get<float64>();
      float64 Bx = config["Bx"].get<float64>();
      float64 By = config["By"].get<float64>();
      float64 Bz = config["Bz"].get<float64>();

      // memory allocation
      allocate();

      for (int iz = Lbz; iz <= Ubz; iz++) {
        for (int iy = Lby; iy <= Uby; iy++) {
          for (int ix = Lbx; ix <= Ubx; ix++) {
            uf(iz, iy, ix, 0) = Ex;
            uf(iz, iy, ix, 1) = Ey;
            uf(iz, iy, ix, 2) = Ez;
            uf(iz, iy, ix, 3) = Bx;
            uf(iz, iy, ix, 4) = By;
            uf(iz, iy, ix, 5) = Bz;
          }
        }
      }

      this->allocate_mpi_buffers();

      // setup for Friedman filter
      this->init_friedman();
    }

    // initialize particles
    {
      int               random_seed = option["random_seed"].get<int>();
      std::mt19937_64   mtp(random_seed);
      std::mt19937_64   mtv(random_seed);
      nix::rand_uniform uniform(0.0, 1.0);
      nix::rand_normal  normal(0.0, 1.0);

      json particle = config["particle"];

      up.resize(Ns);
      for (int is = 0; is < Ns; is++) {
        int     np = particle[is]["np"].get<int>();
        int     mp = np * dims[0] * dims[1] * dims[2];
        int64   id = mp;
        float64 ro = particle[is]["ro"].get<float64>();
        float64 qm = particle[is]["qm"].get<float64>();
        float64 vt = particle[is]["vt"].get<float64>();

        id *= this->myid;

        up[is]     = std::make_shared<ParticleType>(mp, *this);
        up[is]->m  = ro / np;
        up[is]->q  = qm * up[is]->m;
        up[is]->Np = mp;

        mtp.seed(random_seed + is);
        for (int ip = 0; ip < up[is]->Np; ip++) {
          float64* ptcl = &up[is]->xu(ip, 0);
          int64*   id64 = reinterpret_cast<int64*>(ptcl);

          ptcl[0] = uniform(mtp) * xlim[2] + xlim[0];
          ptcl[1] = uniform(mtp) * ylim[2] + ylim[0];
          ptcl[2] = uniform(mtp) * zlim[2] + zlim[0];
          ptcl[3] = normal(mtv) * vt;
          ptcl[4] = normal(mtv) * vt;
          ptcl[5] = normal(mtv) * vt;
          id64[6] = id + ip;
        }
      }

      // initial sort
      this->sort_particle(up);
    }
  }
};

class PollingChunk : public PicChunk
{
public:
  PollingChunk(int id, int incomplete_queries, std::vector<int>& completion_order)
      : PicChunk({1, 1, 1}, {false, false, true}, id), incomplete_queries(incomplete_queries),
        completion_order(completion_order)
  {
  }

  int set_boundary_query(int, int sendrecv) override
  {
    if (sendrecv == -1 && incomplete_queries > 0) {
      incomplete_queries--;
      return 0;
    }
    return 1;
  }

  void set_boundary_end(int) override
  {
    completion_order.push_back(get_id());
  }

private:
  int               incomplete_queries;
  std::vector<int>& completion_order;
};

class TestInterface : public PicApplicationInterface
{
public:
  PtrChunk create_chunk(nix::Dims3D dims, nix::Bool3D has_dim, int id) override
  {
    return std::make_unique<TestChunk>(dims, has_dim, id);
  }
};

std::string replace_all(std::string text, const std::string& needle, const std::string& value)
{
  std::size_t pos = 0;
  while ((pos = text.find(needle, pos)) != std::string::npos) {
    text.replace(pos, needle.size(), value);
    pos += value.size();
  }
  return text;
}

const std::string default_diagnostics = R"TOML(
[[diagnostic]]
  name = 'history'
  begin = 1
  interval = 1000000
)TOML";

std::filesystem::path write_config_for_grid(const GridConfig& cfg, int rank,
                                            bool               with_ascent     = false,
                                            const std::string& mpi_thread_mode = "auto",
                                            const std::string& diagnostics = default_diagnostics)
{
  const char*           tmpdir_env = std::getenv("PICNIX_TMPDIR");
  std::filesystem::path base       = tmpdir_env != nullptr ? tmpdir_env : ".";
  std::error_code       ec;
  std::filesystem::create_directories(base, ec);

  std::filesystem::path config_path = base / "test_pic_application.toml";

#if PICNIX_ENABLE_PETSC
  const char* config_template = R"TOML(
 [application]
   [application.option]
      seed_type = 'fixed'
      mpi_thread_mode = '@MPI_THREAD_MODE@'
   [application.poisson_petsc]
    ksp_type = 'cg'
    pc_type = 'gamg'
    ksp_rtol = 1.0e-14

[parameter]
  Nx = @NX@
  Ny = @NY@
  Nz = @NZ@
  Cx = @CX@
  Cy = @CY@
  Cz = @CZ@
  Ex = 0.0
  Ey = 0.0
  Ez = 0.0
  Bx = 0.05
  By = 0.10
  Bz = 0.15
  Ns = 2
  cc = 1.0
  delt = 0.1
  delh = 1.0

[[parameter.particle]]
  np = 5
  qm = 1.0
  ro = 1.0
  vt = 1.0

[[parameter.particle]]
  np = 5
  qm = -1.0
  ro = 1.0
  vt = 1.0

@DIAGNOSTICS@
@ASCENT_DIAGNOSTIC@
)TOML";
#else
  const char* config_template = R"TOML(
 [application]
   [application.option]
      seed_type = 'fixed'
      mpi_thread_mode = '@MPI_THREAD_MODE@'
   [application.poisson_basic]
     max_iter = 2000
     tol = 1.0e-12

[parameter]
  Nx = @NX@
  Ny = @NY@
  Nz = @NZ@
  Cx = @CX@
  Cy = @CY@
  Cz = @CZ@
  Ex = 0.0
  Ey = 0.0
  Ez = 0.0
  Bx = 0.05
  By = 0.10
  Bz = 0.15
  Ns = 2
  cc = 1.0
  delt = 0.1
  delh = 1.0

[[parameter.particle]]
  np = 5
  qm = 1.0
  ro = 1.0
  vt = 1.0

[[parameter.particle]]
  np = 5
  qm = -1.0
  ro = 1.0
  vt = 1.0

@DIAGNOSTICS@
@ASCENT_DIAGNOSTIC@
)TOML";
#endif

  if (rank == 0) {
    std::string config = config_template;
    config             = replace_all(config, "@NX@", std::to_string(cfg.nx));
    config             = replace_all(config, "@NY@", std::to_string(cfg.ny));
    config             = replace_all(config, "@NZ@", std::to_string(cfg.nz));
    config             = replace_all(config, "@CX@", std::to_string(cfg.cx));
    config             = replace_all(config, "@CY@", std::to_string(cfg.cy));
    config             = replace_all(config, "@CZ@", std::to_string(cfg.cz));
    config             = replace_all(config, "@MPI_THREAD_MODE@", mpi_thread_mode);
    config             = replace_all(config, "@DIAGNOSTICS@", diagnostics);
    config             = replace_all(config, "@ASCENT_DIAGNOSTIC@",
                         with_ascent ? "\n[[diagnostic]]\n  name = 'ascent'\n  begin = 0\n  "
                                                   "interval = 1\n  actions = 'ascent_empty_actions.yaml'\n  "
                                                   "publish_electric_field = true\n  "
                                                   "publish_magnetic_field = true\n  "
                                                   "publish_mass_current = true\n  "
                                                   "publish_energy_momentum = true\n  "
                                                   "publish_raw_fields = true\n  "
                                                   "publish_raw_particles = true\n"
                                                 : "");

    std::ofstream ofs(config_path);
    ofs << config;
    if (with_ascent) {
      std::ofstream actions(config_path.parent_path() / "ascent_empty_actions.yaml");
      actions << "[]\n";
    }
  }

  return config_path;
}

void cleanup_tmpdir(int rank)
{
  const char* tmpdir_env = std::getenv("PICNIX_TMPDIR");
  if (tmpdir_env == nullptr) {
    return;
  }

  if (rank == 0) {
    std::error_code ec;
    std::filesystem::remove_all(tmpdir_env, ec);
  }
}

void cleanup_config_and_tmpdir(const std::filesystem::path& config_path, int rank)
{
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    std::filesystem::remove(config_path);
    std::filesystem::remove(config_path.parent_path() / "ascent_empty_actions.yaml");
  }
  MPI_Barrier(MPI_COMM_WORLD);
  cleanup_tmpdir(rank);
}

CliArgs make_cli_args(const std::filesystem::path&    config_path,
                      const std::vector<std::string>& extra_args = {})
{
  CliArgs cli;
  cli.args = {
      "./test_pic_application",
      "-c",
      config_path.string(),
  };
  cli.args.insert(cli.args.end(), extra_args.begin(), extra_args.end());
  cli.argv = nix::ArgParser::convert_to_clargs(cli.args);
  return cli;
}

void cleanup_checkpoint(const std::filesystem::path& prefix, int rank)
{
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    std::filesystem::remove(prefix.string() + ".msgpack");
    std::filesystem::remove(prefix.string() + ".status.json");
    std::filesystem::remove(prefix.string() + ".status.json.tmp");
    std::filesystem::remove_all(prefix);
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

float64 compute_kappa_component(float64 k, float64 h)
{
  return (k == 0.0) ? 0.0 : std::sin(0.5 * k * h) / (0.5 * h);
}

float64 analytic_source(float64 kz, float64 ky, float64 kx, float64 z, float64 y, float64 x)
{
  return std::sin(kx * x) * std::sin(ky * y) * std::sin(kz * z);
}

float64 analytic_solution(float64 kz, float64 ky, float64 kx, float64 kappa2_sum, float64 z,
                          float64 y, float64 x)
{
  return analytic_source(kz, ky, kx, z, y, x) / kappa2_sum;
}

TEST_CASE("pic_application_interface_smoke", "[np=1][np=8]")
{
  int nprocess = get_mpi_size();
  int rank     = get_mpi_rank();

  if (nprocess != 1 && nprocess != 8) {
    SUCCEED("Skipping test: only np=1 or np=8 are supported.");
    return;
  }

  const GridConfig      grid_config = GridConfig{8, 8, 8, 2, 2, 2};
  std::filesystem::path config_path = write_config_for_grid(grid_config, rank);

  MPI_Barrier(MPI_COMM_WORLD);

  CliArgs         cli       = make_cli_args(config_path);
  auto            interface = std::make_shared<TestInterface>();
  TestApplication app(cli.argc(), cli.cargv(), interface);

  REQUIRE(app.main() == 0);

  cleanup_config_and_tmpdir(config_path, rank);
}

TEST_CASE("FUNNELED completion polls past an incomplete chunk")
{
  std::vector<int>                        completion_order;
  std::vector<nix::Application::PtrChunk> chunks;
  chunks.push_back(std::make_unique<PollingChunk>(0, 2, completion_order));
  chunks.push_back(std::make_unique<PollingChunk>(1, 0, completion_order));

  auto            interface = std::make_shared<TestInterface>();
  TestApplication app(0, nullptr, interface);
  app.complete_boundaries_for_test(std::move(chunks));

  REQUIRE(completion_order == std::vector<int>{1, 0});
}

#if PICNIX_ENABLE_ASCENT
TEST_CASE("PicApplication runs Ascent diagnostic through finalization", "[ASCENT][np=1]")
{
  if (!require_mpi_size(1)) {
    return;
  }

  const GridConfig grid_config = {8, 8, 8, 1, 1, 1};
  const int        rank        = get_mpi_rank();
  const auto       config_path = write_config_for_grid(grid_config, rank, true);

  MPI_Barrier(MPI_COMM_WORLD);

  CliArgs         cli       = make_cli_args(config_path);
  auto            interface = std::make_shared<TestInterface>();
  TestApplication app(cli.argc(), cli.cargv(), interface);

  REQUIRE(app.main() == 0);

  cleanup_config_and_tmpdir(config_path, rank);
}
#endif

TEST_CASE("pic_application_writes_complete_checkpoint_status", "[np=1][np=8]")
{
  int nprocess = get_mpi_size();
  int rank     = get_mpi_rank();

  if (nprocess != 1 && nprocess != 8) {
    SUCCEED("Skipping test: only np=1 or np=8 are supported.");
    return;
  }

  const GridConfig      grid_config = GridConfig{8, 8, 8, 2, 2, 2};
  std::filesystem::path config_path = write_config_for_grid(grid_config, rank);
  std::filesystem::path checkpoint  = config_path.parent_path() / "test_pic_checkpoint";

  cleanup_checkpoint(checkpoint, rank);
  MPI_Barrier(MPI_COMM_WORLD);

  CliArgs         cli       = make_cli_args(config_path, {"-s", checkpoint.string()});
  auto            interface = std::make_shared<TestInterface>();
  TestApplication app(cli.argc(), cli.cargv(), interface);

  REQUIRE(app.main() == 0);

  int status_valid = 1;
  if (rank == 0) {
    std::ifstream status_file(checkpoint.string() + ".status.json");
    json          status                = json::parse(status_file, nullptr, false);
    const auto    normalized_checkpoint = std::filesystem::absolute(checkpoint).lexically_normal();

    status_valid = status_file.is_open() && status.is_object() && status.contains("status") &&
                   status.contains("prefix") && status.contains("nprocess") &&
                   status.contains("curstep") && status.contains("curtime") &&
                   status.contains("timestamp") && status["status"] == "complete" &&
                   status["prefix"] == normalized_checkpoint.string() &&
                   status["nprocess"] == nprocess;
  }
  MPI_Bcast(&status_valid, 1, MPI_INT, 0, MPI_COMM_WORLD);

  cleanup_checkpoint(checkpoint, rank);
  cleanup_config_and_tmpdir(config_path, rank);

  REQUIRE(status_valid == 1);
}

std::vector<json> read_msgpack_stream(const std::filesystem::path& path)
{
  std::ifstream             ifs(path, std::ios::binary);
  std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                                  std::istreambuf_iterator<char>());
  std::vector<json>         records;

  // records are written by json::to_msgpack, so re-encoding gives each record's size
  std::size_t offset = 0;
  while (offset < bytes.size()) {
    json record = json::from_msgpack(bytes.begin() + offset, bytes.end(), false);
    records.push_back(record);
    offset += json::to_msgpack(record).size();
  }

  return records;
}

int run_test_application(const std::filesystem::path&    config_path,
                         const std::vector<std::string>& extra_args, int stop_step)
{
  CliArgs         cli       = make_cli_args(config_path, extra_args);
  auto            interface = std::make_shared<TestInterface>();
  TestApplication app(cli.argc(), cli.cargv(), interface);
  app.stop_step = stop_step;
  return app.main();
}

// write a test configuration whose outputs go to basedir
std::filesystem::path write_restart_config(const GridConfig& cfg, int rank,
                                           const std::filesystem::path& basedir,
                                           const std::string&           diagnostics)
{
  auto config_path = write_config_for_grid(cfg, rank, false, "auto", diagnostics);

  if (rank == 0) {
    std::ifstream ifs(config_path);
    std::string   config((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    ifs.close();
    config = replace_all(config, " [application]\n",
                         fmt::format(" [application]\n   basedir = '{}'\n", basedir.string()));
    std::ofstream ofs(config_path);
    ofs << config;
  }
  MPI_Barrier(MPI_COMM_WORLD);

  return config_path;
}

TEST_CASE("restarted runs append to history, resource, and log streams", "[np=1][np=8]")
{
  int nprocess = get_mpi_size();
  int rank     = get_mpi_rank();

  if (nprocess != 1 && nprocess != 8) {
    SUCCEED("Skipping test: only np=1 or np=8 are supported.");
    return;
  }

  namespace fs = std::filesystem;

  // diagnostics run before the push, and a checkpoint is taken after the step is incremented
  auto diagnostics = [](int begin) {
    return fmt::format("\n[[diagnostic]]\n  name = 'history'\n  begin = {0}\n  interval = 1\n"
                       "\n[[diagnostic]]\n  name = 'resource'\n  begin = {0}\n  interval = 1\n"
                       "  node = 'stats'\n",
                       begin);
  };

  const GridConfig grid_config = GridConfig{8, 8, 8, 2, 2, 2};
  const char*      tmpdir_env  = std::getenv("PICNIX_TMPDIR");
  const fs::path   basedir     = fs::absolute(tmpdir_env != nullptr ? tmpdir_env : ".") / "restart";
  const fs::path   history     = basedir / "history.txt";
  const fs::path   resource    = basedir / "resource.msgpack";
  const fs::path   log         = basedir / "log.msgpack";
  const fs::path   checkpoint  = basedir / "checkpoint";
  const fs::path   checkpoint2 = basedir / "checkpoint2";

  if (rank == 0) {
    fs::remove_all(basedir);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  // fresh run: steps 0-3, checkpoint at step 4
  auto config_path = write_restart_config(grid_config, rank, basedir, diagnostics(0));
  REQUIRE(run_test_application(config_path, {"-s", checkpoint.string()}, 4) == 0);

  // restart from step 4: steps 4-6
  REQUIRE(run_test_application(config_path, {"-l", checkpoint.string(), "-s", checkpoint2.string()},
                               7) == 0);

  // restart from step 4 again with begin = 4: steps 4-5; must not remove the files
  config_path = write_restart_config(grid_config, rank, basedir, diagnostics(4));
  REQUIRE(run_test_application(config_path, {"-l", checkpoint.string()}, 6) == 0);

  std::vector<int> history_steps;
  std::vector<int> history_restarts;
  int              history_headers = 0;
  std::vector<int> resource_steps;
  std::vector<int> resource_restarts;
  std::vector<int> log_steps;
  std::vector<int> log_restarts;

  if (rank == 0) {
    std::ifstream ifs(history);
    std::string   line;
    while (std::getline(ifs, line)) {
      if (line.rfind("# restart_step = ", 0) == 0) {
        history_restarts.push_back(std::stoi(line.substr(17)));
        history_steps.push_back(-1);
      } else if (line.rfind("#", 0) == 0) {
        history_headers++;
      } else if (line.empty() == false) {
        history_steps.push_back(std::stoi(line));
      }
    }

    for (const auto& record : read_msgpack_stream(resource)) {
      if (record.contains("restart")) {
        resource_restarts.push_back(record["restart"]["restart_step"].get<int>());
        resource_steps.push_back(-1);
      } else {
        resource_steps.push_back(record["step"].get<int>());
      }
    }

    for (const auto& record : read_msgpack_stream(log)) {
      if (record.is_object() == false) {
        continue;
      }
      // every step writes one timestamp record
      if (record.contains("restart")) {
        log_restarts.push_back(record["restart"]["restart_step"].get<int>());
        log_steps.push_back(-1);
        CHECK(record["step"] == 4);
      } else if (record.contains("timestamp")) {
        log_steps.push_back(record["step"].get<int>());
      }
    }
  }

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    fs::remove_all(basedir);
  }
  cleanup_config_and_tmpdir(config_path, rank);

  if (rank == 0) {
    // -1 marks the position of a restart marker
    const std::vector<int> expected_steps = {0, 1, 2, 3, -1, 4, 5, 6, -1, 4, 5};
    CHECK(history_headers == 1);
    CHECK(history_steps == expected_steps);
    CHECK(history_restarts == std::vector<int>{4, 4});
    CHECK(resource_steps == expected_steps);
    CHECK(resource_restarts == std::vector<int>{4, 4});
    CHECK(log_steps == expected_steps);
    CHECK(log_restarts == std::vector<int>{4, 4});
  }
}

TEST_CASE("runs without basedir write to the current directory", "[np=1][np=8]")
{
  int nprocess = get_mpi_size();
  int rank     = get_mpi_rank();

  if (nprocess != 1 && nprocess != 8) {
    SUCCEED("Skipping test: only np=1 or np=8 are supported.");
    return;
  }

  namespace fs = std::filesystem;

  const auto diagnostics = std::string("\n[[diagnostic]]\n  name = 'history'\n"
                                       "  begin = 0\n  interval = 1\n");

  const GridConfig grid_config = GridConfig{8, 8, 8, 2, 2, 2};
  const char*      tmpdir_env  = std::getenv("PICNIX_TMPDIR");
  const fs::path   workdir = fs::absolute(tmpdir_env != nullptr ? tmpdir_env : ".") / "nobasedir";
  const fs::path   cwd     = fs::current_path();

  // the default configuration leaves application.basedir unset
  auto config_path =
      fs::absolute(write_config_for_grid(grid_config, rank, false, "auto", diagnostics));

  if (rank == 0) {
    fs::remove_all(workdir);
    fs::create_directories(workdir);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  int status = -1;
  {
    // PicApplication prepends PICNIX_TMPDIR to basedir, so run without it; the guard restores
    // the environment and working directory even if the run throws
    struct Guard {
      fs::path    cwd;
      bool        has_tmpdir;
      std::string tmpdir;
      ~Guard()
      {
        fs::current_path(cwd);
        if (has_tmpdir == true) {
          setenv("PICNIX_TMPDIR", tmpdir.c_str(), 1);
        }
      }
    } guard{cwd, tmpdir_env != nullptr, tmpdir_env != nullptr ? tmpdir_env : ""};

    unsetenv("PICNIX_TMPDIR");
    fs::current_path(workdir);
    status = run_test_application(config_path, {}, 2);
  }

  bool has_history = false;
  bool has_profile = false;
  if (rank == 0) {
    has_history = fs::exists(workdir / "history.txt");
    has_profile = fs::exists(workdir / "profile.msgpack");
  }

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    fs::remove_all(workdir);
  }
  cleanup_config_and_tmpdir(config_path, rank);

  CHECK(status == 0);
  if (rank == 0) {
    CHECK(has_history);
    CHECK(has_profile);
  }
}

TEST_CASE("raw JSON metadata records the diagnostic that wrote it", "[np=1][np=8]")
{
  int nprocess = get_mpi_size();
  int rank     = get_mpi_rank();

  if (nprocess != 1 && nprocess != 8) {
    SUCCEED("Skipping test: only np=1 or np=8 are supported.");
    return;
  }

  namespace fs = std::filesystem;

  // custom prefixes do not tell which diagnostic wrote the files
  const std::map<std::string, std::string> prefixes = {
      {"field", "emf"}, {"particle", "sample"}, {"tracker", "orbit"}, {"load", "balance"}};

  std::string diagnostics;
  for (const auto& [name, prefix] : prefixes) {
    diagnostics += fmt::format("\n[[diagnostic]]\n  name = '{}'\n  prefix = '{}'\n"
                               "  begin = 0\n  interval = 1\n",
                               name, prefix);
  }

  const GridConfig grid_config = GridConfig{8, 8, 8, 2, 2, 2};
  const char*      tmpdir_env  = std::getenv("PICNIX_TMPDIR");
  const fs::path   basedir = fs::absolute(tmpdir_env != nullptr ? tmpdir_env : ".") / "metadata";

  if (rank == 0) {
    fs::remove_all(basedir);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  auto config_path = write_restart_config(grid_config, rank, basedir, diagnostics);
  REQUIRE(run_test_application(config_path, {}, 1) == 0);

  std::map<std::string, std::string> recorded;
  int                                tmp_files = 0;
  if (rank == 0) {
    for (const auto& [name, prefix] : prefixes) {
      std::ifstream ifs(basedir / prefix / fmt::format("{}.json", nix::format_step(0)));
      if (ifs.is_open() == false) {
        continue;
      }
      json root        = json::parse(ifs);
      recorded[prefix] = root["meta"].value("diagnostic", std::string{});
    }
    // every JSON file was committed under its final name
    for (const auto& entry : fs::recursive_directory_iterator(basedir)) {
      if (entry.path().extension() == ".tmp") {
        tmp_files++;
      }
    }
  }

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    fs::remove_all(basedir);
  }
  cleanup_config_and_tmpdir(config_path, rank);

  if (rank == 0) {
    for (const auto& [name, prefix] : prefixes) {
      CHECK(recorded[prefix] == name);
    }
    CHECK(tmp_files == 0);
  }
}

TEST_CASE("PicApplication solve_poisson analytic periodic", "[np=8]")
{
  if (!require_mpi_size(8)) {
    return;
  }

  const float64 tol  = 1.0e-12;
  const int     rank = get_mpi_rank();
  const int     mz   = 1;
  const int     my   = 2;
  const int     mx   = 3;

  const GridConfig      grid_config = {32, 32, 32, 4, 4, 4};
  std::filesystem::path config_path = write_config_for_grid(grid_config, rank);

  MPI_Barrier(MPI_COMM_WORLD);

  CliArgs         cli       = make_cli_args(config_path);
  auto            interface = std::make_shared<TestInterface>();
  TestApplication app(cli.argc(), cli.cargv(), interface);

  app.initialize_for_test(cli.argc(), cli.cargv());
  app.update_poisson_efield_from_analytic(mz, my, mx);
  app.require_poisson_error_below(mz, my, mx, tol);
  app.finalize_for_test();

  cleanup_config_and_tmpdir(config_path, rank);
}

TEST_CASE("PicApplication preserves Gauss's law in each MPI thread mode", "[np=8]")
{
  if (!require_mpi_size(8)) {
    return;
  }

  const float64    tol         = 1.0e-12;
  const int        rank        = get_mpi_rank();
  const GridConfig grid_config = GridConfig{32, 32, 32, 4, 4, 4};

  int                      thread_provided = MPI_THREAD_SINGLE;
  std::vector<std::string> modes           = {"funneled"};
  MPI_Query_thread(&thread_provided);
  if (thread_provided >= MPI_THREAD_MULTIPLE) {
    modes.push_back("multiple");
  }

  for (const auto& mode : modes) {
    DYNAMIC_SECTION(mode)
    {
      std::filesystem::path config_path = write_config_for_grid(grid_config, rank, false, mode);

      MPI_Barrier(MPI_COMM_WORLD);

      CliArgs         cli       = make_cli_args(config_path);
      auto            interface = std::make_shared<TestInterface>();
      TestApplication app(cli.argc(), cli.cargv(), interface);

      app.initialize_for_test(cli.argc(), cli.cargv());

      app.update_poisson_efield_from_particle();
      app.require_divergence_error_below(tol);

      app.push();
      app.require_divergence_error_below(tol);

      app.finalize_for_test();

      cleanup_config_and_tmpdir(config_path, rank);
    }
  }
}
