# Apple Clang with Homebrew Open MPI or MPICH on macOS
#
# Apple Clang ships without OpenMP, so this cache builds without it; PIC-NIX
# then runs one thread per MPI rank. CMAKE_SYSTEM_NAME is left unset because
# setting it makes CMake treat the build as a cross-compilation.

set(CMAKE_CXX_COMPILER "mpicxx" CACHE FILEPATH "C++ compiler")
set(CMAKE_CXX_FLAGS "-O3" CACHE STRING "C++ compiler flags")
