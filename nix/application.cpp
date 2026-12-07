// -*- C++ -*-

#include "application.hpp"

#include "chunk.hpp"
#include "diag.hpp"
#include "diag/adios.hpp"
#include "memory.hpp"
#include "mpistream.hpp"

NIX_NAMESPACE_BEGIN

json Application::to_json()
{
  json state = {{"timestamp", nix::wall_clock()},
                {"wclock", wclock},
                {"ndims", ndims},
                {"cdims", cdims},
                {"curstep", curstep},
                {"curtime", curtime},
                {"thisrank", thisrank},
                {"nprocess", nprocess},
                {"nthread", nthread},
                {"configuration", cfgparser->get_root()},
                {"chunkmap", chunkmap->to_json()}};

  return state;
}

bool Application::from_json(json& state)
{
  json current_state = to_json();

  bool consistency = true;

  consistency &= current_state["ndims"] == state["ndims"];
  consistency &= current_state["cdims"] == state["cdims"];
  consistency &= current_state["nprocess"] == state["nprocess"];
  consistency &= current_state["configuration"]["parameter"] == state["configuration"]["parameter"];

  json current_sfc = current_state["chunkmap"].value("sfc_first_axis", json(nullptr));
  json saved_sfc   = state["chunkmap"].value("sfc_first_axis", json(nullptr));
  consistency &= current_sfc == saved_sfc;

  if (consistency == false) {
    ERROR << fmt::format("Trying to load inconsistent state");
  } else {
    curstep = state["curstep"].get<int>();
    curtime = state["curtime"].get<float64>();
    chunkmap->from_json(state["chunkmap"]);
  }

  return consistency;
}

int Application::main()
{

  initialize(cl_argc, cl_argv);
  DEBUG1 << fmt::format("initialize");

  setup_chunks();
  DEBUG1 << fmt::format("setup_chunks");

  save_profile();
  initialize_checkpointing();

  while (is_push_needed()) {

    diagnostic();
    DEBUG1 << fmt::format("step[{}] diagnostic", format_step(curstep));

    push();
    DEBUG1 << fmt::format("step[{}] push", format_step(curstep));

    rebalance();
    DEBUG1 << fmt::format("step[{}] rebalance", format_step(curstep));

    take_log();
    DEBUG1 << fmt::format("step[{}] logging", format_step(curstep));

    increment_time();

    checkpoint_if_due();

    if (check_memory_limit()) {
      DEBUG1 << fmt::format("step[{}] memory limit exceeded", format_step(curstep));
      break;
    }

    if (get_available_etime() < 0) {
      DEBUG1 << fmt::format("step[{}] run out of time", format_step(curstep));
      break;
    }
  }

  DEBUG1 << fmt::format("finalize");
  finalize();

  return memory_limit_hit ? 2 : 0;
}

void Application::initialize(int argc, char** argv)
{
  curstep = 0;
  curtime = 0.0;

  // process-wide malloc arena policy; must run before any large allocation
  nix::configure_allocator();

  argparser = create_argparser();
  argparser->parse_check(argc, argv);

  cfgparser = create_cfgparser();
  cfgparser->parse_file(argparser->get_config());
  initialize_checkpoint_configuration();

  // memory limit monitoring options
  {
    auto option = cfgparser->get_application()["option"];
    if (option.is_object()) {
      rank_memory_limit_gb  = option.value("rank_memory_limit_gb", 0.0);
      node_memory_limit_gb  = option.value("node_memory_limit_gb", 0.0);
      memory_check_interval = option.value("memory_check_interval", 100);
    }
  }

  initialize_mpi(&argc, &argv);
  initialize_mpi_thread_mode();

  statehandler = create_statehandler();
  balancer     = create_balancer();
  logger       = create_logger();
  chunkmap     = create_chunkmap();

  initialize_debugprinting();
  initialize_dimensions();
  initialize_domain();
  initialize_diagnostic();
}

void Application::finalize()
{
  float64 shutdown_begin = nix::wall_clock();
  json    log            = {{"unixtime", shutdown_begin}, {"curtime", curtime}};

  logger->append(curstep, "shutdown_begin", log);
  logger->flush();

  if (argparser->get_save() != "") {
    std::string prefix = argparser->get_save();
    save_checkpoint(prefix, "final");
  }

  float64 shutdown_end = nix::wall_clock();
  log                  = {
      {"elapsed", shutdown_end - shutdown_begin}, {"unixtime", shutdown_end}, {"curtime", curtime}};
  logger->append(curstep, "shutdown_end", log);
  logger->flush();

  finalize_diagnostic();
  finalize_mpi();
}

void Application::finalize_diagnostic()
{
  for (auto& diagnostic : diagvec) {
    diagnostic->shutdown();
  }

  diagvec.clear();
}

void Application::initialize_mpi(int* argc, char*** argv)
{
  nthread = nix::get_max_threads();

  {
    int thread_requested = get_mpi_thread_requested();
    mpi_thread_provided  = -1;
    int mpi_initialized  = 0;

    MPI_Initialized(&mpi_initialized);

    if (mpi_initialized == 0) {
      MPI_Init_thread(argc, argv, thread_requested, &mpi_thread_provided);
      is_mpi_init_called_by_me = true;
    } else {
      MPI_Query_thread(&mpi_thread_provided);
    }
  }

  MPI_Comm_size(MPI_COMM_WORLD, &nprocess);
  MPI_Comm_rank(MPI_COMM_WORLD, &thisrank);

  wclock = wall_clock();
  MPI_Bcast(&wclock, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

  {
    namespace fs = std::filesystem;

    json        config            = cfgparser->get_application();
    std::string path              = "";
    int         max_files_per_dir = 1000;

    initialize_base_directory();

    if (config.contains("mpistream") == false) {

      MpiStream::initialize(path, max_files_per_dir);
    } else if (config["mpistream"].is_object() == true) {

      config            = config["mpistream"];
      path              = fs::path(get_basedir()) / config.value("path", path);
      max_files_per_dir = config.value("max_files_per_dir", max_files_per_dir);
      MpiStream::initialize(path, max_files_per_dir);
    } else if (config["mpistream"] == false) {

    } else {
      ERROR << fmt::format("Ignore invalid configuration for mpistream\n");
    }
  }
}

int Application::get_mpi_thread_requested() const
{
  auto        option     = cfgparser->get_application()["option"];
  std::string configured = option.is_object() ? option.value("mpi_thread_mode", "auto") : "auto";

  switch (parse_mpi_thread_mode(configured)) {
  case MpiThreadMode::Multiple:
    return MPI_THREAD_MULTIPLE;
  case MpiThreadMode::Funneled:
    return MPI_THREAD_FUNNELED;
  case MpiThreadMode::Auto:
    return MPI_THREAD_FUNNELED;
  }
  return MPI_THREAD_FUNNELED;
}

void Application::initialize_mpi_thread_mode()
{
  auto        option     = cfgparser->get_application()["option"];
  std::string configured = option.is_object() ? option.value("mpi_thread_mode", "auto") : "auto";

  mpi_thread_mode = parse_mpi_thread_mode(configured);
  if (mpi_thread_mode == MpiThreadMode::Auto) {
    // FUNNELED is the safe default: MULTIPLE is slower on common
    // thread-safe MPI runtimes (e.g. Intel MPI serialization) and is
    // only used when explicitly requested and provided.
    mpi_thread_mode = MpiThreadMode::Funneled;
  }

  assert_mpi(mpi_thread_mode != MpiThreadMode::Multiple ||
                 mpi_thread_provided >= MPI_THREAD_MULTIPLE,
             "`mpi_thread_mode = multiple` requires MPI_THREAD_MULTIPLE");
  assert_mpi(mpi_thread_mode != MpiThreadMode::Funneled ||
                 mpi_thread_provided >= MPI_THREAD_FUNNELED,
             "`mpi_thread_mode = funneled` requires MPI_THREAD_FUNNELED or higher");
}

void Application::finalize_mpi()
{

  MpiStream::finalize();
  Diag::finalize();

  if (is_mpi_init_called_by_me) {
    MPI_Finalize();
  }
}

void Application::assert_mpi(bool condition, std::string msg)
{
  if (condition == false) {
    MpiStream::finalize();
    ERROR << msg << std::endl;
    MPI_Abort(MPI_COMM_WORLD, -1);
  }
}

void Application::initialize_base_directory()
{
  if (thisrank == 0 && is_initial_run() == true) {
    namespace fs = std::filesystem;

    std::string basedir = get_basedir();
    if (basedir != "" && fs::exists(basedir) == false) {
      fs::create_directory(basedir);
      nix::sync_directory(basedir);
    }
  }

  MPI_Barrier(MPI_COMM_WORLD);
}

void Application::initialize_debugprinting()
{
  DebugPrinter::init();
  DebugPrinter::set_level(argparser->get_verbosity());
}

void Application::initialize_dimensions()
{
  ndims[0] = cfgparser->get_Nz();
  ndims[1] = cfgparser->get_Ny();
  ndims[2] = cfgparser->get_Nx();
  ndims[3] = ndims[0] * ndims[1] * ndims[2];

  cdims[0] = cfgparser->get_Cz();
  cdims[1] = cfgparser->get_Cy();
  cdims[2] = cfgparser->get_Cx();
  cdims[3] = cdims[0] * cdims[1] * cdims[2];
}

void Application::initialize_domain()
{
}

void Application::initialize_workload()
{
  balancer->fill_load(1.0);
}

void Application::initialize_diagnostic()
{
  if (get_iomode() == "adios" && AdiosWriter::available() == false) {
    ERROR << "application.iomode = adios requires an ADIOS2-enabled build";
    MPI_Abort(MPI_COMM_WORLD, -1);
  }
  Diag::initialize(get_basedir(), get_iomode(), cfgparser->get_config_dir(),
                   is_initial_run() == false);
}

void Application::setup_chunks_init()
{
  {
    const int numchunk_global = cdims[3];

    if (numchunk_global < nprocess) {
      ERROR << fmt::format("Number of processes should not exceed number of chunks");
      ERROR << fmt::format("* number of processes = {:8d}", nprocess);
      ERROR << fmt::format("* number of chunks    = {:8d}", numchunk_global);
      finalize();
      exit(-1);
    }
  }

  initialize_workload();
  auto boundary = balancer->assign_initial(nprocess);
  chunkmap->set_rank_boundary(boundary);

  Bool3D has_dim{
      (ndims[0] == 1 && cdims[0] == 1) ? false : true,
      (ndims[1] == 1 && cdims[1] == 1) ? false : true,
      (ndims[2] == 1 && cdims[2] == 1) ? false : true,
  };
  Dims3D dims{
      ndims[0] / cdims[0],
      ndims[1] / cdims[1],
      ndims[2] / cdims[2],
  };

  {
    bool is_1d = has_dim[0] == false && has_dim[1] == false && has_dim[2] == true;
    bool is_2d = has_dim[0] == false && has_dim[1] == true && has_dim[2] == true;
    bool is_3d = has_dim[0] == true && has_dim[1] == true && has_dim[2] == true;

    if (is_1d == false && is_2d == false && is_3d == false) {
      ERROR << fmt::format("Invalid dimension");
      ERROR << fmt::format("* has_dim = {} {} {}", has_dim[0], has_dim[1], has_dim[2]);
      finalize();
      exit(-1);
    }
  }

  for (int i = 0, id = boundary[thisrank]; id < boundary[thisrank + 1]; i++, id++) {
    if (chunkmap->is_chunk_active(id) == true) {
      chunkvec.push_back(interface->create_chunk(dims, has_dim, id));
    }
  }
  chunkvec.set_neighbors(chunkmap);

  for (int i = 0; i < chunkvec.size(); i++) {
    int offset[3];
    auto [iz, iy, ix] = chunkmap->get_coordinate(chunkvec[i]->get_id());

    offset[0] = iz * ndims[0] / cdims[0];
    offset[1] = iy * ndims[1] / cdims[1];
    offset[2] = ix * ndims[2] / cdims[2];
    chunkvec[i]->set_global_context(offset, ndims);
  }

  for (int i = 0; i < chunkvec.size(); i++) {
    auto config      = cfgparser->get_parameter();
    config["option"] = cfgparser->get_application()["option"];
    chunkvec[i]->setup(config);
  }
}

void Application::setup_chunks()
{
  if (argparser->get_load() != "") {
    std::string prefix = resolve_checkpoint_load_prefix(argparser->get_load());
    bool        status = prefix != "" && statehandler->load(get_interface(), prefix);
    assert_mpi(status == true, "invalid checkpoint status");
    Diag::set_restart_step(curstep);

    // mark the restart in the log before any record of this run
    {
      json log = {{"restart_step", curstep}, {"unixtime", nix::wall_clock()}};
      logger->mark_restart(curstep, log);
    }

    for (int slot = 0; slot < checkpoint_slot_count; slot++) {
      if (prefix == get_checkpoint_prefix(slot)) {
        checkpoint_slot = (slot + 1) % checkpoint_slot_count;
        statehandler->write_status(get_interface(), get_checkpoint_prefix(checkpoint_slot),
                                   "in_progress", false);
        break;
      }
    }

    // the load path does not construct the neighbor pointers; rebuild them so
    // that rank-local exchanges work from the first step after a restart
    chunkvec.set_neighbors(chunkmap);
  } else {
    setup_chunks_init();
  }

  assert_mpi(validate_chunks() == true, "invalid chunks after setup_chunks");
}

bool Application::validate_chunks()
{
  bool status = chunkvec.validate(chunkmap);

  MPI_Allreduce(MPI_IN_PLACE, &status, 1, MPI_CXX_BOOL, MPI_LAND, MPI_COMM_WORLD);

  return status;
}

bool Application::rebalance()
{
  const int nchunk_global = cdims[3];

  bool status   = false;
  json log      = {};
  json config   = cfgparser->get_application()["rebalance"];
  int  interval = 100;
  int  loglevel = 0;

  DEBUG2 << "rebalance() start";
  float64 wclock1 = nix::wall_clock();

  if (config.is_null() == false) {
    interval = config.value("interval", interval);
    loglevel = config.value("loglevel", loglevel);
  }

  if (curstep > 0 && curstep % interval == 0) {
    auto interface = get_interface();
    balancer->update_global_load(interface);

    auto boundary = chunkmap->get_rank_boundary();
    boundary      = balancer->assign(boundary);

    balancer->sendrecv_chunk(interface, boundary);
    chunkmap->set_rank_boundary(boundary);
    chunkvec.set_neighbors(chunkmap);

    assert_mpi(validate_chunks() == true, "invalid chunks after rebalance");

    status = true;
  }

  if (loglevel >= 1 && curstep % interval == 0) {

    log["boundary"] = chunkmap->get_rank_boundary();
  }

  DEBUG2 << "rebalance() end";
  float64 wclock2 = nix::wall_clock();

  log["elapsed"] = wclock2 - wclock1;
  log["status"]  = status;
  logger->append(curstep, "rebalance", log);

  return status;
}

void Application::diagnostic()
{
  DEBUG2 << "diagnostic() start";
  float64 wclock1 = nix::wall_clock();

  json config = cfgparser->get_diagnostic();

  for (json::iterator it = config.begin(); it != config.end(); ++it) {
    auto element = *it;

    if (element.contains("name") == false)
      return;

    for (auto& diag : diagvec) {
      if (diag->match(element["name"])) {
        (*diag)(element);
      }
    }
  }

  MPI_Barrier(MPI_COMM_WORLD);

  DEBUG2 << "diagnostic() end";
  float64 wclock2 = nix::wall_clock();

  json log = {{"elapsed", wclock2 - wclock1}};
  logger->append(curstep, "diagnostic", log);
}

void Application::save_profile()
{
  if (is_initial_run() == true) {
    statehandler->save_application(get_interface(), "profile");
  }
}

void Application::initialize_checkpoint_configuration()
{
  checkpoint_interval = 0.0;
  checkpoint_prefix   = "checkpoint";

  auto application = cfgparser->get_application();
  if (application.contains("checkpoint") && application["checkpoint"].is_object()) {
    auto checkpoint     = application["checkpoint"];
    checkpoint_interval = checkpoint.value("interval", checkpoint_interval);
    checkpoint_prefix   = checkpoint.value("prefix", checkpoint_prefix);
  }

  if (checkpoint_interval > 0.0 && argparser->get_save() != "") {
    const std::string save_prefix = normalize_checkpoint_prefix(argparser->get_save());
    for (int slot = -1; slot < checkpoint_slot_count; slot++) {
      const std::string periodic_prefix =
          normalize_checkpoint_prefix(slot < 0 ? checkpoint_prefix : get_checkpoint_prefix(slot));
      if (save_prefix == periodic_prefix) {
        std::cerr << "Final checkpoint prefix must differ from the periodic checkpoint prefix and "
                     "its slots when periodic checkpointing is enabled\n";
        exit(1);
      }
    }
  }
}

void Application::initialize_checkpointing()
{
  if (checkpoint_interval <= 0.0) {
    return;
  }

  const int latest_slot = find_latest_checkpoint_slot();
  checkpoint_slot       = (latest_slot + 1) % checkpoint_slot_count;

  if (thisrank == 0) {
    checkpoint_wclock = nix::wall_clock();
  }
  MPI_Bcast(&checkpoint_wclock, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
}

bool Application::checkpoint_if_due()
{
  if (checkpoint_interval <= 0.0) {
    return false;
  }

  bool due = false;
  if (thisrank == 0) {
    due = nix::wall_clock() - checkpoint_wclock >= checkpoint_interval;
  }
  MPI_Bcast(&due, 1, MPI_CXX_BOOL, 0, MPI_COMM_WORLD);

  if (due == false) {
    return false;
  }

  const std::string prefix  = get_checkpoint_prefix(checkpoint_slot);
  bool              status  = save_checkpoint(prefix, "periodic");
  int               success = status ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &success, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

  if (success == 1) {
    checkpoint_slot = (checkpoint_slot + 1) % checkpoint_slot_count;
  }

  if (thisrank == 0) {
    checkpoint_wclock = nix::wall_clock();
  }
  MPI_Bcast(&checkpoint_wclock, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

  return success == 1;
}

bool Application::save_checkpoint(const std::string& prefix, const std::string& reason)
{
  const float64 checkpoint_save_begin = nix::wall_clock();
  json          log                   = {{"prefix", prefix},
                                         {"reason", reason},
                                         {"unixtime", checkpoint_save_begin},
                                         {"curtime", curtime}};
  logger->append(curstep, "checkpoint_save_begin", log);
  logger->flush();

  const bool status = statehandler->save(get_interface(), prefix);

  const float64 checkpoint_save_end = nix::wall_clock();
  log                               = {{"prefix", prefix},
                                       {"reason", reason},
                                       {"elapsed", checkpoint_save_end - checkpoint_save_begin},
                                       {"unixtime", checkpoint_save_end},
                                       {"curtime", curtime},
                                       {"status", status}};
  logger->append(curstep, "checkpoint_save_end", log);
  logger->flush();

  return status;
}

int Application::find_latest_checkpoint_slot()
{
  int latest_slot = -1;

  if (thisrank == 0) {
    float64 latest_timestamp = -std::numeric_limits<float64>::infinity();
    int     latest_step      = -1;

    for (int slot = 0; slot < checkpoint_slot_count; slot++) {
      const std::string status_filename =
          statehandler->get_status_filename(get_checkpoint_prefix(slot));
      std::ifstream ifs(status_filename);
      if (ifs.is_open() == false) {
        continue;
      }

      json              status          = json::parse(ifs, nullptr, false);
      const std::string expected_prefix = normalize_checkpoint_prefix(get_checkpoint_prefix(slot));
      if (status.is_discarded() || status.is_object() == false ||
          status.contains("status") == false || status["status"].is_string() == false ||
          status["status"] != "complete" || status.contains("prefix") == false ||
          status["prefix"].is_string() == false || status["prefix"] != expected_prefix ||
          status.contains("curstep") == false || status["curstep"].is_number_integer() == false ||
          status.contains("timestamp") == false || status["timestamp"].is_number() == false ||
          status.contains("nprocess") == false || status["nprocess"].is_number_integer() == false ||
          status["nprocess"].get<int>() != nprocess) {
        continue;
      }

      const int     step      = status["curstep"].get<int>();
      const float64 timestamp = status["timestamp"].get<float64>();
      if (std::isfinite(timestamp) == false) {
        continue;
      }

      if (timestamp > latest_timestamp || (timestamp == latest_timestamp && step > latest_step)) {
        latest_timestamp = timestamp;
        latest_step      = step;
        latest_slot      = slot;
      }
    }
  }

  MPI_Bcast(&latest_slot, 1, MPI_INT, 0, MPI_COMM_WORLD);
  return latest_slot;
}

std::string Application::get_checkpoint_prefix(int slot) const
{
  return checkpoint_prefix + "." + std::to_string(slot);
}

std::string Application::normalize_checkpoint_prefix(const std::string& prefix)
{
  return std::filesystem::absolute(std::filesystem::path(get_basedir()) /
                                   std::filesystem::path(prefix))
      .lexically_normal()
      .string();
}

std::string Application::resolve_checkpoint_load_prefix(const std::string& prefix)
{
  if (prefix != checkpoint_prefix) {
    return prefix;
  }

  const int latest_slot = find_latest_checkpoint_slot();
  if (latest_slot < 0) {
    if (thisrank == 0) {
      DEBUG0 << fmt::format(
          "No complete periodic checkpoint found for prefix {}; trying exact prefix", prefix);
    }
    return prefix;
  }

  checkpoint_slot = (latest_slot + 1) % checkpoint_slot_count;
  return get_checkpoint_prefix(latest_slot);
}

bool Application::is_initial_run()
{
  return argparser->get_load() == "";
}

bool Application::is_push_needed()
{
  if (curtime < argparser->get_physical_time_max() + cfgparser->get_delt()) {
    return true;
  }
  return false;
}

bool Application::check_memory_limit()
{
  if (memory_check_interval <= 0 || (rank_memory_limit_gb <= 0 && node_memory_limit_gb <= 0)) {
    return false;
  }
  if (curstep % memory_check_interval != 0) {
    return false;
  }

  bool         exceeded = false;
  const double rank_rss = static_cast<double>(nix::get_process_rss());

  int available = rank_rss > 0 ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &available, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (available == 0) {
    return false;
  }

  if (rank_memory_limit_gb > 0) {
    // the worst rank decides
    double max_rss = 0;
    MPI_Allreduce(&rank_rss, &max_rss, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    exceeded = max_rss / 1.0e9 > rank_memory_limit_gb;
  }

  if (node_memory_limit_gb > 0) {
    // the worst node decides; node sum via the intra-node reduce and the
    // inter-node max. The node communicators are created on the fly (the
    // same split pattern as Diag::Info) since the check runs only every
    // memory_check_interval steps.
    MPI_Comm intra_comm = MPI_COMM_NULL;
    MPI_Comm inter_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, thisrank, MPI_INFO_NULL, &intra_comm);
    int intra_rank = 0;
    MPI_Comm_rank(intra_comm, &intra_rank);
    MPI_Comm_split(MPI_COMM_WORLD, intra_rank != 0, thisrank, &inter_comm);

    double node_sum = 0;
    double node_max = 0;
    MPI_Reduce(&rank_rss, &node_sum, 1, MPI_DOUBLE, MPI_SUM, 0, intra_comm);
    if (intra_rank == 0) {
      MPI_Allreduce(&node_sum, &node_max, 1, MPI_DOUBLE, MPI_MAX, inter_comm);
    }
    MPI_Bcast(&node_max, 1, MPI_DOUBLE, 0, intra_comm);
    exceeded = exceeded || (node_max / 1.0e9 > node_memory_limit_gb);

    MPI_Comm_free(&intra_comm);
    MPI_Comm_free(&inter_comm);
  }

  if (exceeded) {
    memory_limit_hit = true;
    json log         = {{"rank_rss_gb", rank_rss / 1.0e9},
                        {"rank_memory_limit_gb", rank_memory_limit_gb},
                        {"node_memory_limit_gb", node_memory_limit_gb}};
    logger->append(curstep, "memory_limit", log);
    logger->flush();
  }

  return exceeded;
}

std::string Application::get_basedir()
{
  return cfgparser->get_application().value("basedir", "");
}

std::string Application::get_iomode()
{
  return cfgparser->get_application().value("iomode", "mpiio");
}

float64 Application::get_available_etime()
{
  float64 etime;

  if (thisrank == 0) {
    etime = wall_clock() - wclock;
  }
  MPI_Bcast(&etime, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

  return argparser->get_elapsed_time_max() - etime;
}

void Application::take_log()
{
  // timestamp
  json log = {{"unixtime", nix::wall_clock()}};
  logger->append(curstep, "timestamp", log);

  logger->log(curstep);
}

void Application::increment_time()
{
  curtime += cfgparser->get_delt();
  curstep++;
}

NIX_NAMESPACE_END
