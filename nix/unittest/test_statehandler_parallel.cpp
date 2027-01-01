// -*- C++ -*-

#include "statehandler.hpp"

#include <catch2/catch_test_macros.hpp>

bool require_mpi_size(int expected);

using namespace nix;

class MockChunk;
class MockApplication;
using ChunkVec = std::vector<std::unique_ptr<MockChunk>>;

struct DataContainer {
  int*      ndims;
  int*      cdims;
  int&      nprocess;
  int&      thisrank;
  int&      curstep;
  float64&  curtime;
  ChunkVec& chunkvec;
};

static const int ndata    = 10;
static int       nextra   = 0; // values that a chunk reads beyond those it has written
static int       ndims[4] = {8, 8, 8, 8 * 8 * 8};
static int       cdims[4] = {2, 2, 2, 2 * 2 * 2};

static float64 get_x_value(int id, int index)
{
  return 100 * id + index;
}

class MockChunk
{
private:
  int     myid;
  float64 myload;

public:
  std::vector<float64> x;

  MockChunk(Dims3D dims, Bool3D has_dim, int id) : myid(id)
  {
    x.resize(ndata);
    std::fill(x.begin(), x.end(), 0.0);
  }

  int get_id()
  {
    return myid;
  }

  int pack(void* buffer, int address)
  {
    int count = address;

    count += memcpy_count(buffer, &myid, sizeof(int), count, 0);
    count += memcpy_count(buffer, x.data(), sizeof(float64) * ndata, count, 0);

    return count;
  }

  int unpack(void* buffer, int address)
  {
    int count = address;

    count += memcpy_count(&myid, buffer, sizeof(int), 0, count);
    count += memcpy_count(x.data(), buffer, sizeof(float64) * ndata, 0, count);

    // a newer layout with more data
    std::vector<float64> extra(nextra);
    count += memcpy_count(extra.data(), buffer, sizeof(float64) * nextra, 0, count);

    return count;
  }
};

template <typename T_Application>
class MockApplicationInterface
{
protected:
  T_Application* app_pointer;

public:
  using PtrChunk = std::unique_ptr<MockChunk>;

  MockApplicationInterface() = default;

  virtual ~MockApplicationInterface() = default;

  // set
  virtual void set_application(T_Application* app)
  {
    app_pointer = app;
  }

  // create chunk
  virtual PtrChunk create_chunk(Dims3D dims, Bool3D has_dim, int id)
  {
    return std::make_unique<MockChunk>(dims, has_dim, id);
  }

  // return data
  virtual DataContainer get_data()
  {
    return app_pointer->get_internal_data();
  }

  // convert to json
  virtual json to_json()
  {
    return app_pointer->to_json();
  }

  // restore from json
  virtual bool from_json(json& state)
  {
    return app_pointer->from_json(state);
  }
};

class MockApplication
{
private:
  using Interface    = MockApplicationInterface<MockApplication>;
  using PtrInterface = std::shared_ptr<Interface>;

  PtrInterface interface;

  int      thisrank;
  int      nprocess;
  int      curstep;
  float64  curtime;
  double   x;
  double   y;
  double   z;
  ChunkVec chunkvec;

public:
  MockApplication()
  {
    MPI_Comm_rank(MPI_COMM_WORLD, &thisrank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocess);

    curstep = 42;
    curtime = 4.2;
    x       = 1.0;
    y       = sqrt(2.0);
    z       = exp(3.0);

    interface = std::make_unique<Interface>();
    interface->set_application(this);
  }

  PtrInterface get_interface()
  {
    return interface;
  }

  DataContainer get_internal_data()
  {
    return {ndims, cdims, nprocess, thisrank, curstep, curtime, chunkvec};
  }

  json to_json()
  {
    json state = {{"timestamp", nix::wall_clock()},
                  {"ndims", ndims},
                  {"cdims", cdims},
                  {"x", x},
                  {"y", y},
                  {"z", z},
                  {"curstep", curstep},
                  {"curtime", curtime},
                  {"nprocess", nprocess},
                  {"thisrank", thisrank}};

    return state;
  }

  bool from_json(json& state)
  {
    json current_state = to_json();

    bool consistency = true;

    consistency &= current_state["ndims"] == state["ndims"];
    consistency &= current_state["cdims"] == state["cdims"];
    consistency &= current_state["x"] == state["x"];
    consistency &= current_state["y"] == state["y"];
    consistency &= current_state["z"] == state["z"];
    consistency &= current_state["nprocess"] == state["nprocess"];

    if (consistency == true) {
      curstep = state["curstep"].get<int>();
      curtime = state["curtime"].get<float64>();
    }

    return consistency;
  }

  void cleanup_checkpoint(std::string prefix)
  {
    MPI_Barrier(MPI_COMM_WORLD);
    if (thisrank == 0) {
      StateHandler statehandler;
      std::filesystem::remove(prefix + ".msgpack");
      std::filesystem::remove(statehandler.get_status_filename(prefix));
      std::filesystem::remove(statehandler.get_status_filename(prefix) + ".tmp");
      std::filesystem::remove_all(prefix);
    }
    MPI_Barrier(MPI_COMM_WORLD);
  }

  void prepare_chunkvec(int numchunk)
  {
    Bool3D has_dim{true, true, true};
    Dims3D dims{ndims[0], ndims[1], ndims[2]};

    chunkvec.resize(0);
    chunkvec.shrink_to_fit();

    for (int i = 0; i < numchunk; i++) {
      int id = i + thisrank * numchunk;
      chunkvec.push_back(get_interface()->create_chunk(dims, has_dim, id));

      // fill data
      for (int j = 0; j < ndata; j++) {
        chunkvec[i]->x[j] = get_x_value(id, j);
      }
    }
  }

  bool validate_chunkvec(int numchunk)
  {
    bool status = true;

    status &= numchunk == chunkvec.size();
    for (int i = 0; i < numchunk; i++) {
      int id = i + thisrank * numchunk;
      status &= chunkvec[i]->get_id() == id;

      for (int j = 0; j < ndata; j++) {
        status &= chunkvec[i]->x[j] == get_x_value(id, j);
      }
    }

    return status;
  }

  void test_save_load_application()
  {
    StateHandler statehandler;

    // save
    bool save = statehandler.save_application(get_interface(), "foo");
    MPI_Barrier(MPI_COMM_WORLD);

    // load
    bool load = statehandler.load_application(get_interface(), "foo");
    MPI_Barrier(MPI_COMM_WORLD);

    // cleanup
    if (thisrank == 0) {
      std::filesystem::remove("foo.msgpack");
    }

    REQUIRE(save == true);
    REQUIRE(load == true);
  }

  void test_save_load_chunkvec()
  {
    const int numchunk = 10;

    StateHandler statehandler;

    prepare_chunkvec(numchunk);

    // save
    bool save = statehandler.save_chunkvec(get_interface(), "foo");
    MPI_Barrier(MPI_COMM_WORLD);

    // load
    bool load = statehandler.load_chunkvec(get_interface(), "foo");
    MPI_Barrier(MPI_COMM_WORLD);

    REQUIRE(validate_chunkvec(numchunk) == true);

    // cleanup
    if (thisrank == 0) {
      std::filesystem::remove_all("foo");
    }

    REQUIRE(save == true);
    REQUIRE(load == true);
  }

  void test_save_load_checkpoint_status()
  {
    const int                   numchunk = 10;
    const std::filesystem::path basedir  = "checkpoint_prefix_normalization";
    const std::string           prefix   = (basedir / "alias" / "foo_checkpoint").string();

    if (thisrank == 0) {
      std::filesystem::remove_all(basedir);
      std::filesystem::create_directories(basedir / "target");
      std::filesystem::create_directory_symlink("target", basedir / "alias");
    }
    MPI_Barrier(MPI_COMM_WORLD);

    StateHandler statehandler;
    cleanup_checkpoint(prefix);
    prepare_chunkvec(numchunk);

    bool save = statehandler.save(get_interface(), prefix);

    int status_valid = 1;
    if (thisrank == 0) {
      std::ifstream ifs(statehandler.get_status_filename(prefix));
      json          status            = json::parse(ifs, nullptr, false);
      const auto    normalized_prefix = std::filesystem::absolute(prefix).lexically_normal();

      status_valid =
          ifs.is_open() && status.is_object() && status.contains("status") &&
          status.contains("prefix") && status.contains("curstep") && status.contains("curtime") &&
          status.contains("nprocess") && status["status"] == "complete" &&
          status["prefix"] == normalized_prefix.string() && status["curstep"] == curstep &&
          status["curtime"] == curtime && status["nprocess"] == nprocess;
    }
    MPI_Bcast(&status_valid, 1, MPI_INT, 0, MPI_COMM_WORLD);

    bool load = statehandler.load(get_interface(), prefix);

    REQUIRE(status_valid == 1);
    REQUIRE(save == true);
    REQUIRE(load == true);
    REQUIRE(validate_chunkvec(numchunk) == true);

    cleanup_checkpoint(prefix);
    if (thisrank == 0) {
      std::filesystem::remove_all(basedir);
    }
    MPI_Barrier(MPI_COMM_WORLD);
  }

  void test_load_accepts_legacy_missing_status()
  {
    const int   numchunk = 10;
    std::string prefix   = "foo_legacy_missing_status";

    StateHandler statehandler;
    cleanup_checkpoint(prefix);
    prepare_chunkvec(numchunk);

    statehandler.save(get_interface(), prefix);
    MPI_Barrier(MPI_COMM_WORLD);
    if (thisrank == 0) {
      std::filesystem::remove(statehandler.get_status_filename(prefix));
    }
    MPI_Barrier(MPI_COMM_WORLD);

    bool load = statehandler.load(get_interface(), prefix);

    REQUIRE(load == true);
    REQUIRE(validate_chunkvec(numchunk) == true);

    cleanup_checkpoint(prefix);
  }

  void test_load_rejects_malformed_status()
  {
    const int   numchunk = 10;
    std::string prefix   = "foo_malformed_status";

    StateHandler statehandler;
    cleanup_checkpoint(prefix);
    prepare_chunkvec(numchunk);

    statehandler.save(get_interface(), prefix);
    MPI_Barrier(MPI_COMM_WORLD);
    if (thisrank == 0) {
      std::ofstream ofs(statehandler.get_status_filename(prefix));
      ofs << "{ invalid json";
    }
    MPI_Barrier(MPI_COMM_WORLD);

    bool load = statehandler.load(get_interface(), prefix);

    REQUIRE(load == false);

    cleanup_checkpoint(prefix);
  }

  void test_load_rejects_different_layout()
  {
    const int   numchunk = 10;
    std::string prefix   = "foo_different_layout";

    StateHandler statehandler;
    cleanup_checkpoint(prefix);
    prepare_chunkvec(numchunk);

    statehandler.save(get_interface(), prefix);

    // every process must report the failure of a single one
    nextra    = thisrank == nprocess - 1 ? ndata : 0;
    bool load = statehandler.load(get_interface(), prefix);
    nextra    = 0;

    REQUIRE(load == false);

    cleanup_checkpoint(prefix);
  }

  void test_load_rejects_incomplete_status()
  {
    const int   numchunk = 10;
    std::string prefix   = "foo_incomplete_status";

    StateHandler statehandler;
    cleanup_checkpoint(prefix);
    prepare_chunkvec(numchunk);

    statehandler.save(get_interface(), prefix);
    statehandler.write_status(get_interface(), prefix, "in_progress", false);

    bool load = statehandler.load(get_interface(), prefix);

    REQUIRE(load == false);

    cleanup_checkpoint(prefix);
  }
};

TEST_CASE("test_save_load_application", "[np=8]")
{
  if (!require_mpi_size(8)) {
    return;
  }
  MockApplication app;
  app.test_save_load_application();
}

TEST_CASE("test_save_load_chunkvec", "[np=8]")
{
  if (!require_mpi_size(8)) {
    return;
  }
  MockApplication app;
  app.test_save_load_chunkvec();
}

TEST_CASE("test_save_load_checkpoint_status", "[np=8]")
{
  if (!require_mpi_size(8)) {
    return;
  }
  MockApplication app;
  app.test_save_load_checkpoint_status();
}

TEST_CASE("test_load_accepts_legacy_missing_status", "[np=8]")
{
  if (!require_mpi_size(8)) {
    return;
  }
  MockApplication app;
  app.test_load_accepts_legacy_missing_status();
}

TEST_CASE("test_load_rejects_malformed_status", "[np=8]")
{
  if (!require_mpi_size(8)) {
    return;
  }
  MockApplication app;
  app.test_load_rejects_malformed_status();
}

TEST_CASE("test_load_rejects_different_layout", "[np=8]")
{
  if (!require_mpi_size(8)) {
    return;
  }
  MockApplication app;
  app.test_load_rejects_different_layout();
}

TEST_CASE("test_load_rejects_incomplete_status", "[np=8]")
{
  if (!require_mpi_size(8)) {
    return;
  }
  MockApplication app;
  app.test_load_rejects_incomplete_status();
}
