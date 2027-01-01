cmake_minimum_required(VERSION 3.23)

# project (standalone build)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(pic CXX)
  option(BUILD_TESTING "Build tests" OFF)
  include(CTest)
endif()

if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(NOT DEFINED PICNIX_DIR)
  set(PICNIX_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)
endif()

if(NOT DEFINED PICNIX_ENABLE_PETSC)
  option(PICNIX_ENABLE_PETSC "Enable PETSc-based solvers" OFF)
endif()

if(NOT DEFINED PICNIX_ENABLE_ASCENT)
  option(PICNIX_ENABLE_ASCENT "Enable Ascent in-situ diagnostics" OFF)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(NIX_BUILD_TESTING OFF CACHE BOOL "Build nix tests" FORCE)
  add_subdirectory(${PICNIX_DIR}/nix ${CMAKE_CURRENT_BINARY_DIR}/nix)
  add_subdirectory(${PICNIX_DIR}/elliptic ${CMAKE_CURRENT_BINARY_DIR}/elliptic)
endif()

# build static library
set(PIC_SOURCES
  pic_chunk.cpp
  pic_application.cpp
  pic_performance.cpp
  pic_poisson.cpp
  pic_poisson_basic.cpp
  pic_poisson_factory.cpp
)

if(PICNIX_ENABLE_PETSC)
  list(APPEND PIC_SOURCES pic_poisson_petsc.cpp)
endif()

if(PICNIX_ENABLE_ASCENT)
  include(${PICNIX_DIR}/nix/cmake/AscentSetup.cmake)
  list(APPEND PIC_SOURCES diag/ascent/blueprint_builder.cpp)
endif()

add_library(pic STATIC ${PIC_SOURCES})

# include directory
target_include_directories(pic PRIVATE ${PICNIX_DIR})
target_include_directories(pic PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(pic PUBLIC elliptic nix)
target_link_libraries(pic PRIVATE std::mdspan)
target_compile_definitions(pic PUBLIC PICNIX_ENABLE_PETSC=$<BOOL:${PICNIX_ENABLE_PETSC}>)

if(PICNIX_ENABLE_ASCENT)
  target_link_libraries(pic PUBLIC nix::ascent)
  target_compile_definitions(pic PUBLIC PICNIX_ENABLE_ASCENT=1)
else()
  target_compile_definitions(pic PUBLIC PICNIX_ENABLE_ASCENT=0)
endif()

if(BUILD_TESTING)
  add_subdirectory(unittest)
endif()
