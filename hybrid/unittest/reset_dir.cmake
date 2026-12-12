# Remove and recreate a test run directory so that no stale output survives.
#
#   cmake -DDIR=<dir> [-DSUBDIRS=<a,b,...>] -P reset_dir.cmake
if(NOT DEFINED DIR OR DIR STREQUAL "")
  message(FATAL_ERROR "reset_dir.cmake: DIR is not set")
endif()

file(REMOVE_RECURSE ${DIR})
file(MAKE_DIRECTORY ${DIR})

if(DEFINED SUBDIRS)
  string(REPLACE "," ";" subdirs "${SUBDIRS}")
  foreach(subdir IN LISTS subdirs)
    file(MAKE_DIRECTORY ${DIR}/${subdir})
  endforeach()
endif()
