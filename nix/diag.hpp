// -*- C++ -*-
#ifndef _DIAG_HPP_
#define _DIAG_HPP_

#include "nix.hpp"

#include <fstream>
#include <iomanip>

NIX_NAMESPACE_BEGIN

class Diag
{
protected:
  class Info; // forward declaration

  /// class to hold MPI information
  class Info
  {
  public:
    MPI_Comm    intra_comm;   // intra-node communicator
    MPI_Comm    inter_comm;   // inter-node communicator
    int         world_rank;   // rank
    int         world_size;   // number of processes
    int         intra_size;   // number of processes in the same node
    int         inter_size;   // number of nodes
    int         intra_rank;   // rank in the same node
    int         inter_rank;   // rank of the node
    std::string basedir;      // base directory
    std::string iomode;       // I/O mode
    std::string config_dir;   // configuration file directory
    bool        is_restart;   // true when loading a checkpoint
    int         restart_step; // checkpoint step, or -1 for a fresh run

    Info(std::string basedir, std::string iomode, std::string config_dir, bool is_restart)
        : basedir(basedir), iomode(iomode), config_dir(config_dir), is_restart(is_restart),
          restart_step(-1)
    {
      MPI_Comm_size(MPI_COMM_WORLD, &world_size);
      MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

      // intra-node communicator
      MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, world_rank, MPI_INFO_NULL,
                          &intra_comm);
      MPI_Comm_size(intra_comm, &intra_size);
      MPI_Comm_rank(intra_comm, &intra_rank);

      // inter-node communicator
      MPI_Comm_split(MPI_COMM_WORLD, intra_rank != 0, world_rank, &inter_comm);
      {
        int buffer[2] = {0, 0};

        MPI_Comm_size(inter_comm, &buffer[0]);
        MPI_Comm_rank(inter_comm, &buffer[1]);

        MPI_Bcast(buffer, 2, MPI_INT, 0, intra_comm);

        inter_size = buffer[0];
        inter_rank = buffer[1];
      }
    }

    ~Info()
    {
      // call free_mpi_comm() explicitly to free communicators
    }

    void free_mpi_comm()
    {
      if (intra_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&intra_comm);
        intra_comm = MPI_COMM_NULL;
      }

      if (inter_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&inter_comm);
        inter_comm = MPI_COMM_NULL;
      }
    }
  };

  inline static std::shared_ptr<Info> info; // MPI information
  std::string                         name; // diagnostic name

public:
  using info_type = Info;

  // constructor
  Diag(std::string name) : name(name)
  {
    make_sure_directory_exists(format_dirname(""));
  }

  virtual ~Diag()
  {
  }

  // Release runtime resources while MPI and diagnostic communicators remain valid.
  virtual void shutdown()
  {
  }

  // main operation
  virtual void operator()(nix::json& config)
  {
    // do nothing
  }

  // check if the given key matches the name
  virtual bool match(std::string key)
  {
    return key == name;
  }

  // check if the diagnostic is required
  virtual bool require_diagnostic(int curstep, json& config)
  {
    return require_diagnostic_impl(curstep, config);
  }

  // check if JSON output is required for this rank
  virtual bool is_json_required()
  {
    bool is_json_required_mpiio = info->iomode == "mpiio" && info->world_rank == 0;
    bool is_json_required_posix = info->iomode == "posix" && info->intra_rank == 0;

    return is_json_required_mpiio || is_json_required_posix;
  }

  ///
  /// The JSON file of a raw output step marks the step as complete: readers find steps by
  /// their JSON files and ignore anything else. Call invalidate_json() on all ranks before
  /// writing the data file and commit_json() on all ranks after closing it.
  ///

  /// remove the JSON file of a step about to be (re)written
  void invalidate_json(std::string filename)
  {
    if (is_json_required() == true) {
      std::error_code ec;
      std::filesystem::remove(filename, ec);
      std::filesystem::remove(filename + ".tmp", ec);
    }

    // no rank writes data while an old JSON file still describes it
    MPI_Barrier(MPI_COMM_WORLD);
  }

  /// write the JSON file of a step once every rank has written its data
  void commit_json(std::string filename, const json& root)
  {
    std::string tmpname = filename + ".tmp";
    bool        written = false;

    if (is_json_required() == true) {
      std::ofstream ofs(tmpname);
      ofs << std::setw(2) << root;
      ofs.close();
      written = ofs.good();
    }

    // every rank has closed its data file
    MPI_Barrier(MPI_COMM_WORLD);

    // a failure loses this step's JSON file only; it must not throw on one rank
    if (is_json_required() == true) {
      std::error_code ec;
      if (written == true) {
        std::filesystem::rename(tmpname, filename, ec);
      }
      if (written == false || ec) {
        ERROR << fmt::format("Failed to write JSON file: {}", filename);
        std::filesystem::remove(tmpname, ec);
      }
    }
  }

  // check if the given step is the initial step
  virtual bool is_initial_step(int curstep, json& config)
  {
    return is_initial_step_impl(curstep, config);
  }

  // get output prefix from config
  virtual std::string get_prefix(json& config, std::string prefix)
  {
    return get_prefix_impl(config, prefix);
  }

  static bool require_diagnostic_impl(int curstep, json& config)
  {
    int interval = config.value("interval", 1);
    int begin    = config.value("begin", 0);
    int end      = config.value("end", std::numeric_limits<int>::max());

    return (curstep >= begin) && (curstep <= end) && ((curstep - begin) % interval == 0);
  }

  static bool is_initial_step_impl(int curstep, json& config)
  {
    int begin = config.value("begin", 0);
    return curstep == begin;
  }

  static std::string get_prefix_impl(json& config, std::string prefix)
  {
    return config.value("prefix", prefix);
  }

  // initialize static info
  static void initialize(std::string basedir, std::string iomode, std::string config_dir,
                         bool is_restart = false)
  {
    info = std::make_shared<Info>(basedir, iomode, config_dir, is_restart);
  }

  static void set_restart_step(int step)
  {
    if (info != nullptr) {
      info->restart_step = step;
    }
  }

  // true when this run was loaded from a checkpoint
  static bool is_restart_run()
  {
    return info != nullptr && info->is_restart;
  }

  // checkpoint step this run restarted from, or -1 for a fresh run
  static int get_restart_step()
  {
    return info != nullptr ? info->restart_step : -1;
  }

  // finalize static info
  static void finalize()
  {
    if (info != nullptr) {
      info->free_mpi_comm();
      info.reset();
    }
  }

  // check if the parent directory of the given path exists
  bool make_sure_directory_exists(std::string path)
  {
    namespace fs = std::filesystem;

    bool is_check_required_mpiio = info->iomode == "mpiio" && info->world_rank == 0;
    bool is_check_required_posix = info->iomode == "posix" && info->intra_rank == 0;
    bool is_check_required_adios = info->iomode == "adios" && info->world_rank == 0;

    if (is_check_required_mpiio || is_check_required_posix || is_check_required_adios) {
      fs::path filepath(path);
      fs::path dirpath = filepath.parent_path();

      // a file directly in the current directory (empty basedir) needs no directory
      if (dirpath.empty() == true || fs::exists(dirpath) == true) {
        return true;
      }

      if (fs::create_directory(dirpath) == true) {
        nix::sync_directory(dirpath.string());
        return true;
      }

      ERROR << fmt::format("Failed to create directory: {}", dirpath.string());

      return false;
    }

    return true;
  }

  std::string format_dirname(std::string prefix)
  {
    namespace fs = std::filesystem;

    std::string basedir = info->basedir;

    if (info->iomode == "mpiio") {
      fs::path dirname = fs::path(basedir) / fs::path(prefix) / "";
      return dirname.string();
    } else if (info->iomode == "posix") {
      std::string nodedir = fmt::format("node{:06d}", info->inter_rank);
      fs::path    dirname = fs::path(basedir) / fs::path(nodedir) / fs::path(prefix) / "";
      return dirname.string();
    } else if (info->iomode == "adios") {
      fs::path dirname = fs::path(basedir) / fs::path(prefix) / "";
      return dirname.string();
    } else {
      ERROR << fmt::format("Unknown I/O mode: {}", info->iomode);
      return "";
    }
  }

  std::string format_filename(std::string prefix, std::string ext, int step)
  {
    return prefix + nix::format_step(step) + ext;
  }
};

NIX_NAMESPACE_END

#endif
