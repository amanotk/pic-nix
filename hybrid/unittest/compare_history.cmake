# Compare two history.txt files of the Hybrid history diagnostic
#
#   cmake -DA=<history_a> -DB=<history_b> [-DMIN_STEPS=<n>] -P compare_history.cmake
#
# Every step written in both files must have the same line (the values are printed with seven
# significant digits), and at least MIN_STEPS (default 1) steps must be common to both. Comment
# lines (starting with #), such as the header and the restart marker, are ignored.

# a script run with -P starts with the policies of CMake 2.x; IN_LIST needs CMP0057 (CMake 3.3)
cmake_minimum_required(VERSION 3.23)

if(NOT DEFINED A OR NOT DEFINED B)
  message(FATAL_ERROR "usage: cmake -DA=<history_a> -DB=<history_b> [-DMIN_STEPS=<n>] -P compare_history.cmake")
endif()
if(NOT DEFINED MIN_STEPS)
  set(MIN_STEPS 1)
endif()

# read the data lines of a history file into <prefix>_steps and <prefix>_line_<step>
function(read_history file prefix)
  if(NOT EXISTS "${file}")
    message(FATAL_ERROR "history file not found: ${file}")
  endif()
  file(STRINGS "${file}" lines)
  set(steps)
  foreach(line IN LISTS lines)
    string(STRIP "${line}" line)
    if(line STREQUAL "" OR line MATCHES "^#")
      continue()
    endif()
    string(REGEX MATCH "^[0-9]+" step "${line}")
    if(step STREQUAL "")
      message(FATAL_ERROR "unexpected line in ${file}: ${line}")
    endif()
    list(APPEND steps ${step})
    set(${prefix}_line_${step} "${line}" PARENT_SCOPE)
  endforeach()
  set(${prefix}_steps ${steps} PARENT_SCOPE)
endfunction()

read_history("${A}" a)
read_history("${B}" b)

set(common 0)
foreach(step IN LISTS a_steps)
  if(NOT step IN_LIST b_steps)
    continue()
  endif()
  math(EXPR common "${common} + 1")
  if(NOT a_line_${step} STREQUAL b_line_${step})
    message(FATAL_ERROR "history differs at step ${step}:\n  ${A}: ${a_line_${step}}\n  ${B}: ${b_line_${step}}")
  endif()
endforeach()

if(common LESS MIN_STEPS)
  message(FATAL_ERROR "only ${common} common steps in ${A} and ${B} (at least ${MIN_STEPS} required)")
endif()
message(STATUS "history matches at ${common} common steps")
