cmake_minimum_required(VERSION 3.20)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(hybrid CXX)
  option(BUILD_TESTING "Build tests" OFF)
  option(PICNIX_BUILD_HYBRID_EXAMPLE "Build hybrid examples" ON)
  include(CTest)
endif()

if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(NOT DEFINED PICNIX_DIR)
  set(PICNIX_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)
endif()

if(NOT DEFINED PICNIX_ENABLE_ASCENT)
  option(PICNIX_ENABLE_ASCENT "Enable Ascent in-situ diagnostics" OFF)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(NIX_BUILD_TESTING OFF CACHE BOOL "Build nix tests" FORCE)
  add_subdirectory(${PICNIX_DIR}/nix ${CMAKE_CURRENT_BINARY_DIR}/nix)
  add_subdirectory(${PICNIX_DIR}/elliptic ${CMAKE_CURRENT_BINARY_DIR}/elliptic)
endif()

add_library(hybrid STATIC
  hybrid_application.cpp
  hybrid_chunk.cpp
  ohm/hybrid_ohm.cpp
  ohm/hybrid_ohm_cg.cpp
  ohm/hybrid_ohm_factory.cpp
  ohm/hybrid_ohm_gs.cpp
  $<$<BOOL:${PICNIX_ENABLE_PETSC}>:ohm/hybrid_ohm_petsc.cpp>
  scheme/ab3.cpp
  scheme/field_fluid.cpp
  scheme/kinetic.cpp
  scheme/ohm.cpp
  scheme/pcc2.cpp
  scheme/phase_speed.cpp
  scheme/rk3.cpp
  scheme/scheme.cpp
  scheme/workspace.cpp
)

target_include_directories(hybrid
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PICNIX_DIR}
)
target_link_libraries(hybrid PUBLIC elliptic nix)

if(PICNIX_ENABLE_ASCENT)
  include(${PICNIX_DIR}/nix/cmake/AscentSetup.cmake)
  target_sources(hybrid PRIVATE diag/ascent.cpp)
  target_link_libraries(hybrid PUBLIC nix::ascent)
  target_compile_definitions(hybrid PUBLIC PICNIX_ENABLE_ASCENT=1)
else()
  target_compile_definitions(hybrid PUBLIC PICNIX_ENABLE_ASCENT=0)
endif()

# examples grouped by model, built into <build>/example/hybrid and <build>/example/qntf
if(PICNIX_BUILD_HYBRID_EXAMPLE)
  add_subdirectory(example/hybrid ${CMAKE_BINARY_DIR}/example/hybrid)
  add_subdirectory(example/qntf ${CMAKE_BINARY_DIR}/example/qntf)
endif()

if(BUILD_TESTING)
  add_subdirectory(unittest)
endif()
