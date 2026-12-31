cmake_minimum_required(VERSION 3.23)

set(CMAKE_POLICY_VERSION_MINIMUM 3.5 CACHE STRING "")
set(CMAKE_POLICY_DEFAULT_CMP0127 NEW)

set(CMAKE_CXX_STANDARD 17)

# project
project(pic-nix CXX)

option(BUILD_TESTING "Build tests" OFF)
include(CTest)

option(PICNIX_BUILD_NIX "Build nix module" ON)
option(PICNIX_BUILD_PIC "Build pic module" ON)
option(PICNIX_BUILD_ELLIPTIC "Build elliptic module" OFF)
option(PICNIX_BUILD_HYBRID "Build hybrid module" OFF)
option(PICNIX_BUILD_HYBRID_EXAMPLE "Build hybrid examples" ON)
option(PICNIX_ENABLE_PETSC "Enable PETSc-based solvers" OFF)
option(PICNIX_ENABLE_ASCENT "Enable Ascent in-situ diagnostics" OFF)
option(PICNIX_ENABLE_ADIOS2 "Enable ADIOS2 diagnostic output" OFF)
set(PICNIX_ADIOS2_ROOT "" CACHE PATH "ADIOS2 installation prefix")

if(NOT DEFINED PICNIX_DIR)
  set(PICNIX_DIR ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# icpx before oneAPI 2024.2 assumes by default that NaN and infinity never occur, and removes checks
# such as std::isfinite; set before the dependencies, since fmt also needs it to print them
if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  add_compile_options(-fhonor-nans -fhonor-infinities)
endif()

# dependency management
option(PICNIX_USE_SYSTEM_LIBS "Prefer system-installed libraries over FetchContent" ON)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/nix/cmake")
include(Dependencies)

# MPI_THREAD_MULTIPLE
option(MPI_THREAD_MULTIPLE "Enable MPI_THREAD_MULTIPLE" ON)
if(MPI_THREAD_MULTIPLE)
    add_compile_definitions(HAS_MPI_THREAD_MULTIPLE)
endif()

# nix
if(PICNIX_BUILD_PIC AND NOT PICNIX_BUILD_NIX)
  set(PICNIX_BUILD_NIX ON CACHE BOOL "Build nix module" FORCE)
endif()

if(PICNIX_BUILD_HYBRID AND NOT PICNIX_BUILD_NIX)
  set(PICNIX_BUILD_NIX ON CACHE BOOL "Build nix module" FORCE)
endif()

if((PICNIX_BUILD_PIC OR PICNIX_BUILD_HYBRID) AND NOT PICNIX_BUILD_ELLIPTIC)
  set(PICNIX_BUILD_ELLIPTIC ON CACHE BOOL "Build elliptic module" FORCE)
endif()

if(PICNIX_BUILD_NIX)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/nix ${CMAKE_CURRENT_BINARY_DIR}/nix)
endif()

# Filesystem package
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/nix")
find_package(Filesystem REQUIRED)

# elliptic (optional)
if(PICNIX_BUILD_ELLIPTIC)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/elliptic ${CMAKE_CURRENT_BINARY_DIR}/elliptic)
endif()

# hybrid (optional)
if(PICNIX_BUILD_HYBRID)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/hybrid ${CMAKE_CURRENT_BINARY_DIR}/hybrid)
endif()

# explicit PIC library
if(PICNIX_BUILD_PIC)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/pic ${CMAKE_CURRENT_BINARY_DIR}/pic)
endif()

# build all executables in pic/example directory into <build>/example/pic
option(PICNIX_BUILD_EXAMPLE "Build example" ON)

if(PICNIX_BUILD_EXAMPLE AND PICNIX_BUILD_PIC)
  add_subdirectory(pic/example ${CMAKE_BINARY_DIR}/example/pic)
endif()
