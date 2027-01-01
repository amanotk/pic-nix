# Find Ascent for the in-situ diagnostics of a module and add the library nix::ascent. Include it in
# the CMakeLists.txt of every module that uses Ascent: the imported targets and the variables
# ASCENT_*_ENABLED are visible only there and below.

set(PICNIX_ASCENT_ROOT "" CACHE PATH "Ascent superbuild installation prefix")

enable_language(C)
find_package(MPI REQUIRED COMPONENTS C CXX)

set(_picnix_ascent_hints)
if(PICNIX_ASCENT_ROOT)
  list(APPEND _picnix_ascent_hints "${PICNIX_ASCENT_ROOT}")
  if(EXISTS "${PICNIX_ASCENT_ROOT}/ascent-checkout/lib/cmake/ascent/AscentConfig.cmake")
    list(APPEND _picnix_ascent_hints "${PICNIX_ASCENT_ROOT}/ascent-checkout")
  endif()
endif()
foreach(_picnix_prefix IN LISTS CMAKE_PREFIX_PATH)
  if(IS_ABSOLUTE "${_picnix_prefix}")
    set(_picnix_prefix_abs "${_picnix_prefix}")
  else()
    get_filename_component(_picnix_prefix_abs "${_picnix_prefix}" ABSOLUTE BASE_DIR "${PICNIX_DIR}")
  endif()
  if(EXISTS "${_picnix_prefix_abs}/ascent-checkout/lib/cmake/ascent/AscentConfig.cmake")
    list(APPEND _picnix_ascent_hints "${_picnix_prefix_abs}/ascent-checkout")
  endif()
endforeach()
find_package(Ascent CONFIG REQUIRED HINTS ${_picnix_ascent_hints})

if(NOT ASCENT_MPI_ENABLED)
  message(FATAL_ERROR "PIC-NIX requires an MPI-enabled Ascent installation")
endif()

if(NOT TARGET ascent::ascent_mpi)
  message(FATAL_ERROR "Ascent was found but ascent::ascent_mpi is unavailable")
endif()

if(NOT ASCENT_PYTHON_ENABLED)
  message(STATUS "Ascent Python extracts will be disabled: Ascent Python support is unavailable")
endif()
if(NOT ASCENT_VTKH_ENABLED)
  message(STATUS "Ascent render tests will be disabled: VTK-h support is unavailable")
endif()

if(NOT TARGET nix_ascent)
  add_subdirectory(${PICNIX_DIR}/nix/diag/ascent ${CMAKE_BINARY_DIR}/nix_ascent)
endif()
