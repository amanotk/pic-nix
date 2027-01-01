if(NOT DEFINED MPIEXEC)
  find_program(MPIEXEC NAMES mpiexec mpirun REQUIRED)
endif()

include(${PICNIX_DIR}/nix/cmake/Catch2Setup.cmake)

add_library(hybrid_obj_serial OBJECT test_serial.cpp)
target_link_libraries(hybrid_obj_serial PRIVATE Catch2::Catch2 hybrid)

add_library(hybrid_obj_parallel OBJECT test_parallel.cpp)
target_link_libraries(hybrid_obj_parallel PRIVATE Catch2::Catch2 hybrid)

add_executable(test_hybrid_cfgparser test_hybrid_cfgparser.cpp)
target_link_libraries(test_hybrid_cfgparser PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_cfgparser COMMAND test_hybrid_cfgparser)

add_executable(test_hybrid_chunk test_hybrid_chunk.cpp)
target_link_libraries(test_hybrid_chunk PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_chunk COMMAND test_hybrid_chunk)

add_executable(test_hybrid_particle test_hybrid_particle.cpp)
target_link_libraries(test_hybrid_particle PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_particle COMMAND test_hybrid_particle)

add_executable(test_hybrid_particle_sorted test_hybrid_particle_sorted.cpp)
target_link_libraries(test_hybrid_particle_sorted PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_particle_sorted COMMAND test_hybrid_particle_sorted)

add_executable(test_hybrid_moment test_hybrid_moment.cpp)
target_link_libraries(test_hybrid_moment PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_moment COMMAND test_hybrid_moment)

add_executable(test_hybrid_fluid test_hybrid_fluid.cpp)
target_link_libraries(test_hybrid_fluid PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_fluid COMMAND test_hybrid_fluid)

add_executable(test_hybrid_entropy test_hybrid_entropy.cpp)
target_link_libraries(test_hybrid_entropy PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_entropy COMMAND test_hybrid_entropy)

add_executable(test_hybrid_field test_hybrid_field.cpp)
target_link_libraries(test_hybrid_field PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_field COMMAND test_hybrid_field)

add_executable(test_hybrid_phasespeed test_hybrid_phasespeed.cpp)
target_link_libraries(test_hybrid_phasespeed PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_phasespeed COMMAND test_hybrid_phasespeed)

add_executable(test_hybrid_ab3_stability test_hybrid_ab3_stability.cpp)
target_link_libraries(test_hybrid_ab3_stability PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_ab3_stability COMMAND test_hybrid_ab3_stability)

add_executable(test_hybrid_mc2 test_hybrid_mc2.cpp)
target_link_libraries(test_hybrid_mc2 PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_mc2 COMMAND test_hybrid_mc2)

add_executable(test_hybrid_corner test_hybrid_corner.cpp)
target_link_libraries(test_hybrid_corner PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_corner COMMAND test_hybrid_corner)

add_executable(test_hybrid_stage test_hybrid_stage.cpp)
target_link_libraries(test_hybrid_stage PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_stage COMMAND test_hybrid_stage)

add_executable(test_hybrid_ohm test_hybrid_ohm.cpp)
target_link_libraries(test_hybrid_ohm PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_ohm COMMAND test_hybrid_ohm)

add_executable(test_hybrid_ohm_gs test_hybrid_ohm_gs.cpp)
target_link_libraries(test_hybrid_ohm_gs PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_ohm_gs COMMAND test_hybrid_ohm_gs)

add_executable(test_hybrid_ohm_cg test_hybrid_ohm_cg.cpp)
target_link_libraries(test_hybrid_ohm_cg PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_ohm_cg COMMAND test_hybrid_ohm_cg)

add_executable(test_hybrid_pcc2 test_hybrid_pcc2.cpp)
target_link_libraries(test_hybrid_pcc2 PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_pcc2 COMMAND test_hybrid_pcc2)

add_executable(test_hybrid_ohm_bridge test_hybrid_ohm_bridge.cpp)
target_link_libraries(test_hybrid_ohm_bridge PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
add_test(NAME test_hybrid_ohm_bridge COMMAND test_hybrid_ohm_bridge)

add_executable(hybrid_shared_state hybrid_shared_state.cpp)
target_link_libraries(hybrid_shared_state PRIVATE hybrid)

# compare the field and fluid outputs of two runs (bitwise by default, or with --rtol)
add_executable(hybrid_compare_output hybrid_compare_output.cpp)
target_link_libraries(hybrid_compare_output PRIVATE nix)

# check the block averages of the field and fluid outputs of a run (the key decimate)
add_executable(hybrid_check_decimate hybrid_check_decimate.cpp)
target_link_libraries(hybrid_check_decimate PRIVATE nix)

# small configurations of the examples for the tests, grouped by model (config/hybrid, config/qntf);
# the example directories hold only the physics run config.toml
set(HYBRID_CONFIG_DIR ${CMAKE_CURRENT_LIST_DIR}/config)

# reference output for the regression tests; see reference/README.md
set(HYBRID_REFERENCE_DIR ${CMAKE_CURRENT_LIST_DIR}/reference)
set(HYBRID_REFERENCE_RTOL 1.0e-12)

# remove and recreate a run directory before a run
set(HYBRID_RESET_DIR ${CMAKE_CURRENT_LIST_DIR}/reset_dir.cmake)

# compare the field and fluid outputs of step <step> in the base directories <dir_a> and <dir_b>
# after the tests <depends>
function(add_hybrid_compare_test name dir_a dir_b step depends)
  set(rtol_args)
  if(ARGC GREATER 5)
    set(rtol_args --rtol ${ARGV5})
  endif()
  add_test(
    NAME ${name}
    COMMAND $<TARGET_FILE:hybrid_compare_output> ${dir_a} ${dir_b} ${step} ${rtol_args}
  )
  set_tests_properties(${name} PROPERTIES DEPENDS "${depends}" TIMEOUT 60)
endfunction()

# compare the diagnostics <diags> (prefixes, e.g. "particle;tracker") of step
# <step> in the base directories <dir_a> and <dir_b> after the tests <depends>, bitwise
function(add_hybrid_particle_compare_test name dir_a dir_b step depends diags)
  set(diag_args)
  foreach(diag IN LISTS diags)
    list(APPEND diag_args --diag ${diag})
  endforeach()
  add_test(
    NAME ${name}
    COMMAND $<TARGET_FILE:hybrid_compare_output> ${dir_a} ${dir_b} ${step} ${diag_args}
  )
  set_tests_properties(${name} PROPERTIES DEPENDS "${depends}" TIMEOUT 60)
endfunction()

# compare the history.txt of the base directories <dir_a> and <dir_b> at the steps written in
# both, at least <min_steps> of them, after the tests <depends> (see compare_history.cmake)
set(HYBRID_COMPARE_HISTORY ${CMAKE_CURRENT_LIST_DIR}/compare_history.cmake)
function(add_hybrid_history_test name dir_a dir_b min_steps depends)
  add_test(
    NAME ${name}
    COMMAND ${CMAKE_COMMAND} -DA=${dir_a}/history.txt -DB=${dir_b}/history.txt
      -DMIN_STEPS=${min_steps} -P ${HYBRID_COMPARE_HISTORY}
  )
  set_tests_properties(${name} PROPERTIES DEPENDS "${depends}" TIMEOUT 60)
endfunction()

function(add_hybrid_mpi_test name target nproc)
  set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
  file(MAKE_DIRECTORY ${tmpdir})
  add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -E make_directory ${tmpdir})
  add_test(NAME ${name} COMMAND ${MPIEXEC} -n ${nproc} $<TARGET_FILE:${target}> --order decl)
  set_tests_properties(${name}
    PROPERTIES
      DEPENDS ${name}_prepare
      LABELS MPI
      PROCESSORS ${nproc}
      TIMEOUT 120
      WORKING_DIRECTORY ${tmpdir}
  )
endfunction()

foreach(target IN ITEMS test_hybrid_boundary test_hybrid_particle_transfer test_hybrid_moment_parallel
                        test_hybrid_ohm_parallel test_hybrid_profile)
  add_executable(${target} ${target}.cpp)
  target_link_libraries(${target} PRIVATE Catch2::Catch2 hybrid_obj_parallel hybrid)
  add_hybrid_mpi_test(${target}_np2 ${target} 2)
  add_hybrid_mpi_test(${target}_np4 ${target} 4)
  add_hybrid_mpi_test(${target}_np8 ${target} 8)
endforeach()

# config_shared.toml sets the scheme pcc2; the same run with ab3
file(READ ${CMAKE_CURRENT_LIST_DIR}/config_shared.toml shared_state_toml)
string(REPLACE "scheme = \"pcc2\"" "scheme = \"ab3\"" shared_state_ab3_toml "${shared_state_toml}")
if(shared_state_ab3_toml STREQUAL shared_state_toml)
  message(FATAL_ERROR "config_shared.toml does not set the scheme pcc2")
endif()
foreach(scheme pcc2 ab3)
  set(shared_state_dir ${CMAKE_CURRENT_BINARY_DIR}/test_hybrid_shared_state_${scheme})
  file(MAKE_DIRECTORY ${shared_state_dir})
  if(scheme STREQUAL "ab3")
    file(WRITE ${shared_state_dir}/config.toml "${shared_state_ab3_toml}")
  else()
    file(WRITE ${shared_state_dir}/config.toml "${shared_state_toml}")
  endif()
  add_test(
    NAME test_hybrid_shared_state_run_${scheme}
    COMMAND
      ${MPIEXEC} -n 1 $<TARGET_FILE:hybrid_shared_state>
      -c ${shared_state_dir}/config.toml -t 0.01
  )
  set_tests_properties(test_hybrid_shared_state_run_${scheme} PROPERTIES
    LABELS MPI
    PROCESSORS 1
    TIMEOUT 120
    WORKING_DIRECTORY ${shared_state_dir}
  )
endforeach()

if(TARGET hybrid_beam)
  function(add_hybrid_zero_step_test name nproc)
    set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
    add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
    add_test(
      NAME ${name}
      COMMAND
        ${MPIEXEC} -n ${nproc} $<TARGET_FILE:hybrid_beam>
        -c ${HYBRID_CONFIG_DIR}/hybrid/beam.toml -t 0
    )
    set_tests_properties(${name}
      PROPERTIES
        DEPENDS ${name}_prepare
        LABELS MPI
        PROCESSORS ${nproc}
        TIMEOUT 60
        WORKING_DIRECTORY ${tmpdir}
    )
  endfunction()

  add_hybrid_zero_step_test(test_hybrid_beam_zero_step_np1 1)
  add_hybrid_zero_step_test(test_hybrid_beam_zero_step_np2 2)

  function(add_hybrid_one_step_test name nproc)
    set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
    add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
    add_test(
      NAME ${name}
      COMMAND
        ${MPIEXEC} -n ${nproc} $<TARGET_FILE:hybrid_beam>
        -c ${HYBRID_CONFIG_DIR}/hybrid/beam.toml -t 0.01
    )
    set_tests_properties(${name}
      PROPERTIES
        DEPENDS ${name}_prepare
        LABELS MPI
        PROCESSORS ${nproc}
        TIMEOUT 60
        WORKING_DIRECTORY ${tmpdir}
    )
  endfunction()

  add_hybrid_one_step_test(test_hybrid_beam_one_step_np1 1)
  add_hybrid_one_step_test(test_hybrid_beam_one_step_np2 2)

  function(add_hybrid_short_run_test name nproc tmax)
    set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
    add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
    add_test(
      NAME ${name}
      COMMAND
        ${MPIEXEC} -n ${nproc} $<TARGET_FILE:hybrid_beam>
        -c ${HYBRID_CONFIG_DIR}/hybrid/beam.toml -t ${tmax}
    )
    set_tests_properties(${name}
      PROPERTIES
        DEPENDS ${name}_prepare
        LABELS MPI
        PROCESSORS ${nproc}
        TIMEOUT 120
        WORKING_DIRECTORY ${tmpdir}
    )
  endfunction()

  add_hybrid_short_run_test(test_hybrid_beam_short_run_np1 1 0.04)
  add_hybrid_short_run_test(test_hybrid_beam_short_run_np2 2 0.04)

  # the same short run with application.iomode = "posix", which writes the output of each node
  # to <basedir>/node<NNNNNN>; the configuration is beam.toml with the I/O mode added
  file(READ ${HYBRID_CONFIG_DIR}/hybrid/beam.toml beam_toml)
  string(REPLACE "[application]\n" "[application]\n  iomode = 'posix'\n" beam_posix_toml
    "${beam_toml}")
  if(beam_posix_toml STREQUAL beam_toml)
    message(FATAL_ERROR "beam.toml has no [application] table for the posix I/O test")
  endif()
  set(HYBRID_BEAM_POSIX_CONFIG ${CMAKE_CURRENT_BINARY_DIR}/config/beam_posix.toml)
  file(WRITE ${HYBRID_BEAM_POSIX_CONFIG} "${beam_posix_toml}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    ${HYBRID_CONFIG_DIR}/hybrid/beam.toml)

  set(name test_hybrid_beam_short_run_posix_np2)
  set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
  add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
  add_test(
    NAME ${name}
    COMMAND
      ${MPIEXEC} -n 2 $<TARGET_FILE:hybrid_beam> -c ${HYBRID_BEAM_POSIX_CONFIG} -t 0.04
  )
  set_tests_properties(${name}
    PROPERTIES
      DEPENDS ${name}_prepare
      LABELS MPI
      PROCESSORS 2
      TIMEOUT 120
      WORKING_DIRECTORY ${tmpdir}
  )

  # Ascent (Ascent-enabled builds): the published data of every chunk must be those in the output
  # files of the same step, and the example actions of PIC must render Hybrid data. The
  # configuration is beam.toml with an `ascent` entry after the other diagnostics.
  if(PICNIX_ENABLE_ASCENT)
    add_executable(test_hybrid_ascent test_hybrid_ascent.cpp)
    target_link_libraries(test_hybrid_ascent PRIVATE Catch2::Catch2 hybrid_obj_serial hybrid)
    add_test(NAME test_hybrid_ascent COMMAND test_hybrid_ascent)
    set_tests_properties(test_hybrid_ascent PROPERTIES LABELS ASCENT)

    # run <name> on <nproc> processes for the steps 0 and 1 with the actions file <actions>; the
    # test <name>_output requires the files <outputs>, each of them written by the actions
    function(add_hybrid_ascent_test name nproc actions outputs)
      string(REPLACE "[application]\n"
        "[[diagnostic]]\n  name = 'ascent'\n  interval = 1\n  actions = '${actions}'\n  publish_momentum_flux = true\n  publish_raw_particles = true\n\n[application]\n"
        beam_ascent_toml "${beam_toml}")
      set(config ${CMAKE_CURRENT_BINARY_DIR}/config/${name}.toml)
      file(WRITE ${config} "${beam_ascent_toml}")

      set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
      add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
      add_test(NAME ${name}
        COMMAND ${MPIEXEC} -n ${nproc} $<TARGET_FILE:hybrid_beam> -c ${config} -t 0.02)
      add_test(NAME ${name}_output COMMAND ${CMAKE_COMMAND} -E md5sum ${outputs})
      set_tests_properties(${name}_prepare PROPERTIES LABELS ASCENT)
      set_tests_properties(${name} PROPERTIES
        DEPENDS ${name}_prepare
        LABELS "MPI;ASCENT"
        PROCESSORS ${nproc}
        TIMEOUT 120
        WORKING_DIRECTORY ${tmpdir}
      )
      set_tests_properties(${name}_output PROPERTIES
        DEPENDS ${name}
        LABELS ASCENT
        WORKING_DIRECTORY ${tmpdir}
      )
    endfunction()

    if(ASCENT_PYTHON_ENABLED AND CONDUIT_PYTHON_ENABLED)
      set(extract ${CMAKE_CURRENT_BINARY_DIR}/ascent_compare_extract)
      configure_file(ascent_compare_extract.py ${extract}.py COPYONLY)
      file(WRITE ${extract}.yaml "- action: 'add_extracts'
  extracts:
    compare:
      type: 'python'
      params:
        file: '${extract}.py'
")
      add_hybrid_ascent_test(test_hybrid_beam_ascent_extract_np2 2 ${extract}.yaml
        "ascent_compare_0.txt;ascent_compare_1.txt")
      set_tests_properties(test_hybrid_beam_ascent_extract_np2 PROPERTIES
        ENVIRONMENT_MODIFICATION
          "PYTHONPATH=path_list_prepend:${PICNIX_DIR}/python/src;PYTHONPATH=path_list_prepend:${CONDUIT_PYTHON_MODULE_DIR}"
      )
    endif()

    if(ASCENT_VTKH_ENABLED)
      add_hybrid_ascent_test(test_hybrid_beam_ascent_render_np1 1
        ${PICNIX_DIR}/pic/example/diagnostics/ascent/render.yaml
        "ascent_B_magnitude_000000.png;ascent_um00_M0_000000.png")
    endif()
  endif()

  # the same short run with application.iomode = "adios" (ADIOS2-enabled builds), fresh and
  # restarted from a checkpoint in the same directory (which adds the segment 0001.bp): its
  # output, read with picnix.hybrid.Run, must match the mpiio short run bitwise. The comparison
  # needs a Python with the adios2, numpy and msgpack modules (HYBRID_ADIOS_PYTHON).
  if(PICNIX_ENABLE_ADIOS2)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    set(HYBRID_ADIOS_PYTHON "${Python3_EXECUTABLE}" CACHE FILEPATH
      "Python with adios2, numpy and msgpack for the Hybrid ADIOS2 tests")
    set(hybrid_adios_python_ok FALSE)
    if(HYBRID_ADIOS_PYTHON)
      execute_process(
        COMMAND ${HYBRID_ADIOS_PYTHON} -c "import adios2, numpy, msgpack"
        RESULT_VARIABLE hybrid_adios_python_result
        OUTPUT_QUIET ERROR_QUIET
      )
      if(hybrid_adios_python_result EQUAL 0)
        set(hybrid_adios_python_ok TRUE)
      endif()
    endif()

    if(hybrid_adios_python_ok)
      string(REPLACE "[application]\n" "[application]\n  iomode = 'adios'\n" beam_adios_toml
        "${beam_toml}")
      set(HYBRID_BEAM_ADIOS_CONFIG ${CMAKE_CURRENT_BINARY_DIR}/config/beam_adios.toml)
      file(WRITE ${HYBRID_BEAM_ADIOS_CONFIG} "${beam_adios_toml}")

      set(name test_hybrid_beam_short_run_adios_np2)
      set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
      add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
      add_test(
        NAME ${name}
        COMMAND
          ${MPIEXEC} -n 2 $<TARGET_FILE:hybrid_beam> -c ${HYBRID_BEAM_ADIOS_CONFIG} -t 0.04
      )
      set_tests_properties(${name}
        PROPERTIES
          DEPENDS ${name}_prepare
          LABELS MPI
          PROCESSORS 2
          TIMEOUT 120
          WORKING_DIRECTORY ${tmpdir}
      )

      set(name test_hybrid_beam_restart_adios_np2)
      set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
      add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
      add_test(
        NAME ${name}_save
        COMMAND
          ${MPIEXEC} -n 2 $<TARGET_FILE:hybrid_beam> -c ${HYBRID_BEAM_ADIOS_CONFIG} -t 0.01
          --save ${tmpdir}/checkpoint
      )
      add_test(
        NAME ${name}_resume
        COMMAND
          ${MPIEXEC} -n 2 $<TARGET_FILE:hybrid_beam> -c ${HYBRID_BEAM_ADIOS_CONFIG} -t 0.04
          --load ${tmpdir}/checkpoint
      )
      set_tests_properties(${name}_save
        PROPERTIES
          DEPENDS ${name}_prepare
          LABELS MPI
          PROCESSORS 2
          TIMEOUT 120
          WORKING_DIRECTORY ${tmpdir}
      )
      set_tests_properties(${name}_resume
        PROPERTIES
          DEPENDS ${name}_save
          LABELS MPI
          PROCESSORS 2
          TIMEOUT 120
          WORKING_DIRECTORY ${tmpdir}
      )

      set(mpiio_profile ${CMAKE_CURRENT_BINARY_DIR}/test_hybrid_beam_short_run_np2/data/profile.msgpack)
      foreach(run IN ITEMS short_run restart)
        set(name test_hybrid_beam_compare_adios_${run})
        if(run STREQUAL "short_run")
          set(adios_dir ${CMAKE_CURRENT_BINARY_DIR}/test_hybrid_beam_short_run_adios_np2)
          set(adios_test test_hybrid_beam_short_run_adios_np2)
        else()
          set(adios_dir ${CMAKE_CURRENT_BINARY_DIR}/test_hybrid_beam_restart_adios_np2)
          set(adios_test test_hybrid_beam_restart_adios_np2_resume)
        endif()
        add_test(
          NAME ${name}
          COMMAND
            ${HYBRID_ADIOS_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/compare_adios.py
            ${adios_dir}/data/profile.msgpack ${mpiio_profile}
            --steps 0 1 2 3 --prefixes field fluid field_decimate fluid_decimate particle
              particle_sample tracker tracker_single
        )
        set_tests_properties(${name}
          PROPERTIES
            DEPENDS "${adios_test};test_hybrid_beam_short_run_np2"
            TIMEOUT 120
            ENVIRONMENT_MODIFICATION "PYTHONPATH=path_list_prepend:${PICNIX_DIR}/python/src"
        )
      endforeach()
    else()
      message(STATUS "Hybrid ADIOS2 tests skipped: set HYBRID_ADIOS_PYTHON to a Python with "
        "adios2, numpy and msgpack")
    endif()
  endif()

  # --- Restart test ---
  function(add_hybrid_restart_test name nproc config)
    set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
    set(checkpoint_dir ${tmpdir}/checkpoint)
    set(save_dir ${tmpdir}/save)
    set(resume_dir ${tmpdir}/resume)
    set(direct_dir ${tmpdir}/direct)
    add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -DSUBDIRS=save,resume,direct -P ${HYBRID_RESET_DIR})
    add_test(
      NAME ${name}_save
      COMMAND
        ${MPIEXEC} -n ${nproc} $<TARGET_FILE:hybrid_beam>
        -c ${config} -t 0.01
        --save ${checkpoint_dir}
    )
    add_test(
      NAME ${name}_resume
      COMMAND
        ${MPIEXEC} -n ${nproc} $<TARGET_FILE:hybrid_beam>
        -c ${config} -t 0.035
        --load ${checkpoint_dir}
    )
    add_test(
      NAME ${name}_direct
      COMMAND
        ${MPIEXEC} -n ${nproc} $<TARGET_FILE:hybrid_beam>
        -c ${config} -t 0.035
    )
    set_tests_properties(${name}_save
      PROPERTIES
        DEPENDS ${name}_prepare
        LABELS MPI
        PROCESSORS ${nproc}
        TIMEOUT 60
        WORKING_DIRECTORY ${save_dir}
    )
    set_tests_properties(${name}_resume
      PROPERTIES
        DEPENDS ${name}_save
        LABELS MPI
        PROCESSORS ${nproc}
        TIMEOUT 60
        WORKING_DIRECTORY ${resume_dir}
    )
    set_tests_properties(${name}_direct
      PROPERTIES
        DEPENDS ${name}_resume
        LABELS MPI
        PROCESSORS ${nproc}
        TIMEOUT 60
        WORKING_DIRECTORY ${direct_dir}
    )
  endfunction()

  add_hybrid_restart_test(test_hybrid_beam_restart_np1 1 ${HYBRID_CONFIG_DIR}/hybrid/beam.toml)
  add_hybrid_restart_test(test_hybrid_beam_restart_np2 2 ${HYBRID_CONFIG_DIR}/hybrid/beam.toml)
  add_hybrid_restart_test(test_hybrid_beam_restart_np4 4 ${HYBRID_CONFIG_DIR}/hybrid/beam_np4.toml)

  # --- Rebalance path test (interval=1, exercises communicator rebinding) ---
  function(add_hybrid_rebalance_test name nproc)
    set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
    set(rebalance_toml ${tmpdir}/config.toml)
    add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
    add_test(
      NAME ${name}_write_config
      COMMAND
        ${CMAKE_COMMAND} -E
        copy ${HYBRID_CONFIG_DIR}/hybrid/beam_rebalance.toml ${rebalance_toml}
    )
    set_tests_properties(${name}_write_config PROPERTIES
      DEPENDS ${name}_prepare
    )
    add_test(
      NAME ${name}_run
      COMMAND
        ${MPIEXEC} -n ${nproc} $<TARGET_FILE:hybrid_beam>
        -c ${rebalance_toml} -t 0.02
    )
    set_tests_properties(${name}_run
      PROPERTIES
        DEPENDS ${name}_write_config
        LABELS MPI
        PROCESSORS ${nproc}
        TIMEOUT 60
        WORKING_DIRECTORY ${tmpdir}
    )
  endfunction()

  add_hybrid_rebalance_test(test_hybrid_beam_rebalance_np1 1)
  add_hybrid_rebalance_test(test_hybrid_beam_rebalance_np2 2)

  # --- Rebalance migration and restart equivalence test ---
  # an optional third argument is the suffix of a variant of the configurations (e.g. "_petsc")
  function(add_hybrid_rebalance_restart_test name nproc)
    set(suffix "")
    if(ARGC GREATER 2)
      set(suffix ${ARGV2})
    endif()
    set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
    set(checkpoint_dir ${tmpdir}/checkpoint)
    set(fixed_dir ${tmpdir}/fixed)
    set(save_dir ${tmpdir}/save)
    set(resume_dir ${tmpdir}/resume)
    set(direct_dir ${tmpdir}/direct)
    set(fixed_config ${HYBRID_CONFIG_DIR}/hybrid/beam_rebalance_skew_fixed${suffix}.toml)
    set(rebalance_config ${HYBRID_CONFIG_DIR}/hybrid/beam_rebalance_skew${suffix}.toml)
    add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -DSUBDIRS=fixed,save,resume,direct -P ${HYBRID_RESET_DIR})
    add_test(
      NAME ${name}_fixed
      COMMAND
        ${MPIEXEC} -n ${nproc} $<TARGET_FILE:hybrid_beam>
        -c ${fixed_config} -t 0.045
    )
    add_test(
      NAME ${name}_save
      COMMAND
        ${MPIEXEC} -n ${nproc} $<TARGET_FILE:hybrid_beam>
        -c ${rebalance_config} -t 0.02
        --save ${checkpoint_dir}
    )
    add_test(
      NAME ${name}_resume
      COMMAND
        ${MPIEXEC} -n ${nproc} $<TARGET_FILE:hybrid_beam>
        -c ${rebalance_config} -t 0.045
        --load ${checkpoint_dir}
    )
    add_test(
      NAME ${name}_direct
      COMMAND
        ${MPIEXEC} -n ${nproc} $<TARGET_FILE:hybrid_beam>
        -c ${rebalance_config} -t 0.045
    )
    set_tests_properties(${name}_fixed
      PROPERTIES
        DEPENDS ${name}_prepare
        LABELS MPI
        PROCESSORS ${nproc}
        TIMEOUT 60
        WORKING_DIRECTORY ${fixed_dir}
    )
    set_tests_properties(${name}_save
      PROPERTIES
        DEPENDS ${name}_fixed
        LABELS MPI
        PROCESSORS ${nproc}
        TIMEOUT 60
        WORKING_DIRECTORY ${save_dir}
    )
    set_tests_properties(${name}_resume
      PROPERTIES
        DEPENDS ${name}_save
        LABELS MPI
        PROCESSORS ${nproc}
        TIMEOUT 60
        WORKING_DIRECTORY ${resume_dir}
    )
    set_tests_properties(${name}_direct
      PROPERTIES
        DEPENDS ${name}_resume
        LABELS MPI
        PROCESSORS ${nproc}
        TIMEOUT 60
        WORKING_DIRECTORY ${direct_dir}
    )
  endfunction()

  add_hybrid_rebalance_restart_test(test_hybrid_beam_rebalance_restart_np2 2)
  # with the time history of the ab3 scheme
  add_hybrid_rebalance_restart_test(test_hybrid_beam_rebalance_restart_ab3_np2 2 _ab3)
  set(rebalance_restart_tests test_hybrid_beam_rebalance_restart_np2
    test_hybrid_beam_rebalance_restart_ab3_np2)
  if(PICNIX_ENABLE_PETSC)
    # the PETSc Ohm's law solver rebuilds its scatter after a migration; its global vectors do
    # not depend on the chunks, so the result does not change either
    add_hybrid_rebalance_restart_test(test_hybrid_beam_rebalance_restart_petsc_np2 2 _petsc)
    list(APPEND rebalance_restart_tests test_hybrid_beam_rebalance_restart_petsc_np2)
  endif()

  # --- np4 variants (Cx=2,Cy=2,Cz=1) ---
  function(add_hybrid_np4_test name nproc tmax)
    set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
    set(config ${HYBRID_CONFIG_DIR}/hybrid/beam_np4.toml)
    add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
    add_test(
      NAME ${name}
      COMMAND
        ${MPIEXEC} -n ${nproc} $<TARGET_FILE:hybrid_beam>
        -c ${config} -t ${tmax}
    )
    set_tests_properties(${name}
      PROPERTIES
        DEPENDS ${name}_prepare
        LABELS MPI
        PROCESSORS ${nproc}
        TIMEOUT 120
        WORKING_DIRECTORY ${tmpdir}
    )
  endfunction()

  add_hybrid_np4_test(test_hybrid_beam_zero_step_np4 4 0)
  add_hybrid_np4_test(test_hybrid_beam_one_step_np4 4 0.01)
  add_hybrid_np4_test(test_hybrid_beam_short_run_np4 4 0.04)
  add_hybrid_np4_test(test_hybrid_beam_one_step_4chunk_np1 1 0.01)
  add_hybrid_np4_test(test_hybrid_beam_one_step_4chunk_np2 2 0.01)
  add_hybrid_np4_test(test_hybrid_beam_short_run_4chunk_np1 1 0.04)

  #
  # --- Output comparisons ---
  #
  # Diagnostics run before each push, so a run with -t T writes the steps before T; the
  # comparisons use the last step written. Same-build comparisons must be bitwise identical.
  #
  set(bindir ${CMAKE_CURRENT_BINARY_DIR})

  # decomposition independence
  add_hybrid_compare_test(test_hybrid_beam_compare_decomposition
    ${bindir}/test_hybrid_beam_short_run_np1/data
    ${bindir}/test_hybrid_beam_short_run_np2/data
    3 "test_hybrid_beam_short_run_np1;test_hybrid_beam_short_run_np2")
  add_hybrid_compare_test(test_hybrid_beam_compare_decomposition_4chunk
    ${bindir}/test_hybrid_beam_short_run_4chunk_np1/data
    ${bindir}/test_hybrid_beam_short_run_np4/data
    3 "test_hybrid_beam_short_run_4chunk_np1;test_hybrid_beam_short_run_np4")
  # with fraction = 1 the particle output holds every particle in chunk order, whatever the
  # decomposition (the samples of fraction < 1 depend on the ranks)
  add_hybrid_particle_compare_test(test_hybrid_beam_compare_decomposition_particle
    ${bindir}/test_hybrid_beam_short_run_np1/data
    ${bindir}/test_hybrid_beam_short_run_np2/data
    3 "test_hybrid_beam_short_run_np1;test_hybrid_beam_short_run_np2" "particle;tracker")
  add_hybrid_particle_compare_test(test_hybrid_beam_compare_decomposition_4chunk_particle
    ${bindir}/test_hybrid_beam_short_run_4chunk_np1/data
    ${bindir}/test_hybrid_beam_short_run_np4/data
    3 "test_hybrid_beam_short_run_4chunk_np1;test_hybrid_beam_short_run_np4"
    "particle;tracker")

  # I/O mode: the posix output of a single node (node000000) must match the mpiio output
  add_hybrid_compare_test(test_hybrid_beam_compare_posix
    ${bindir}/test_hybrid_beam_short_run_np2/data
    ${bindir}/test_hybrid_beam_short_run_posix_np2/data/node000000
    3 "test_hybrid_beam_short_run_np2;test_hybrid_beam_short_run_posix_np2")
  add_hybrid_particle_compare_test(test_hybrid_beam_compare_posix_particle
    ${bindir}/test_hybrid_beam_short_run_np2/data
    ${bindir}/test_hybrid_beam_short_run_posix_np2/data/node000000
    3 "test_hybrid_beam_short_run_np2;test_hybrid_beam_short_run_posix_np2"
    "field_decimate;fluid_decimate;particle;particle_sample;tracker;tracker_single")
  add_hybrid_history_test(test_hybrid_beam_compare_posix_history
    ${bindir}/test_hybrid_beam_short_run_np2/data
    ${bindir}/test_hybrid_beam_short_run_posix_np2/data/node000000
    3 "test_hybrid_beam_short_run_np2;test_hybrid_beam_short_run_posix_np2")

  # restart: the resumed run must reproduce the direct run, at the restored step 1 and at the
  # steps 2 and 3 after it (the output of a step is written before its push)
  foreach(nproc IN ITEMS 1 2 4)
    set(restart test_hybrid_beam_restart_np${nproc})
    if(nproc EQUAL 4)
      set(particle_diags "particle;tracker")
    else()
      set(particle_diags "particle;particle_sample;tracker")
    endif()
    foreach(step IN ITEMS 1 2 3)
      add_hybrid_compare_test(${restart}_compare_step${step}
        ${bindir}/${restart}/direct/data
        ${bindir}/${restart}/resume/data
        ${step} "${restart}_direct;${restart}_resume")
      add_hybrid_particle_compare_test(${restart}_compare_particle_step${step}
        ${bindir}/${restart}/direct/data
        ${bindir}/${restart}/resume/data
        ${step} "${restart}_direct;${restart}_resume" "${particle_diags}")
    endforeach()
    add_hybrid_history_test(${restart}_compare_history
      ${bindir}/${restart}/direct/data
      ${bindir}/${restart}/resume/data
      3 "${restart}_direct;${restart}_resume")
  endforeach()

  # rebalance: migration and restart after rebalance must not change the result (with PETSc,
  # GAMG reuses its interpolation from the earlier set-ups, so that the resumed run agrees only to
  # the solver tolerance)
  foreach(rebalance IN LISTS rebalance_restart_tests)
    set(resume_rtol)
    if(rebalance MATCHES "petsc")
      set(resume_rtol --fixed-rtol 1.0e-8)
    endif()
    # (checkpoint at step 2; the runs write steps up to 4)
    foreach(step IN ITEMS 2 3 4)
      add_hybrid_compare_test(${rebalance}_compare_fixed_step${step}
        ${bindir}/${rebalance}/fixed/data
        ${bindir}/${rebalance}/direct/data
        ${step} "${rebalance}_fixed;${rebalance}_direct")
      add_test(
        NAME ${rebalance}_compare_resume_step${step}
        COMMAND
          $<TARGET_FILE:hybrid_compare_output> ${bindir}/${rebalance}/direct/data
          ${bindir}/${rebalance}/resume/data ${step} ${resume_rtol}
      )
      set_tests_properties(${rebalance}_compare_resume_step${step}
        PROPERTIES DEPENDS "${rebalance}_direct;${rebalance}_resume" TIMEOUT 60)
      add_hybrid_particle_compare_test(${rebalance}_compare_fixed_particle_step${step}
        ${bindir}/${rebalance}/fixed/data
        ${bindir}/${rebalance}/direct/data
        ${step} "${rebalance}_fixed;${rebalance}_direct" "particle;tracker")
      add_test(
        NAME ${rebalance}_compare_resume_particle_step${step}
        COMMAND
          $<TARGET_FILE:hybrid_compare_output> ${bindir}/${rebalance}/direct/data
          ${bindir}/${rebalance}/resume/data ${step} --diag particle --diag tracker
          ${resume_rtol}
      )
      set_tests_properties(${rebalance}_compare_resume_particle_step${step}
        PROPERTIES DEPENDS "${rebalance}_direct;${rebalance}_resume" TIMEOUT 60)
    endforeach()
    add_hybrid_history_test(${rebalance}_compare_fixed_history
      ${bindir}/${rebalance}/fixed/data
      ${bindir}/${rebalance}/direct/data
      5 "${rebalance}_fixed;${rebalance}_direct")
    add_hybrid_history_test(${rebalance}_compare_resume_history
      ${bindir}/${rebalance}/direct/data
      ${bindir}/${rebalance}/resume/data
      3 "${rebalance}_direct;${rebalance}_resume")
  endforeach()

  # regression against the stored reference output (20 steps)
  function(add_hybrid_regression_test name nproc config reference)
    set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
    add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
    add_test(
      NAME ${name}_run
      COMMAND
        ${MPIEXEC} -n ${nproc} $<TARGET_FILE:hybrid_beam>
        -c ${config} -t 0.205
    )
    set_tests_properties(${name}_run
      PROPERTIES
        DEPENDS ${name}_prepare
        LABELS MPI
        PROCESSORS ${nproc}
        TIMEOUT 120
        WORKING_DIRECTORY ${tmpdir}
    )
    add_hybrid_compare_test(${name}_compare
      ${HYBRID_REFERENCE_DIR}/hybrid/${reference}
      ${tmpdir}/data
      20 ${name}_run ${HYBRID_REFERENCE_RTOL})
  endfunction()

  set(beam_config ${HYBRID_CONFIG_DIR}/hybrid/beam.toml)
  set(beam_np4_config ${HYBRID_CONFIG_DIR}/hybrid/beam_np4.toml)
  add_hybrid_regression_test(test_hybrid_beam_regression_np1 1 ${beam_config} beam)
  add_hybrid_regression_test(test_hybrid_beam_regression_np2 2 ${beam_config} beam)
  add_hybrid_regression_test(test_hybrid_beam_np4_regression_np1 1 ${beam_np4_config} beam_np4)
  add_hybrid_regression_test(test_hybrid_beam_np4_regression_np4 4 ${beam_np4_config} beam_np4)

  # --- tracker particles ---
  # the particles marked at step 0 are those of the selection, and the tracker writes the same
  # particles at every step, also after they moved to another chunk or process; the comparisons
  # above cover the decomposition, the I/O modes and the restart
  add_executable(hybrid_check_tracker hybrid_check_tracker.cpp)
  target_link_libraries(hybrid_check_tracker PRIVATE hybrid)
  add_test(NAME test_hybrid_beam_tracker
    COMMAND hybrid_check_tracker ${bindir}/test_hybrid_beam_regression_np2/data 20)
  set_tests_properties(test_hybrid_beam_tracker PROPERTIES
    DEPENDS test_hybrid_beam_regression_np2_run TIMEOUT 60)
  add_test(NAME test_hybrid_beam_tracker_rebalance
    COMMAND hybrid_check_tracker ${bindir}/test_hybrid_beam_rebalance_restart_np2/direct/data 4)
  set_tests_properties(test_hybrid_beam_tracker_rebalance PROPERTIES
    DEPENDS test_hybrid_beam_rebalance_restart_np2_direct TIMEOUT 60)

  # --- block averages of the field and fluid diagnostics (the key decimate) ---
  add_test(NAME test_hybrid_beam_decimate
    COMMAND hybrid_check_decimate ${bindir}/test_hybrid_beam_regression_np2/data 20 2)
  set_tests_properties(test_hybrid_beam_decimate PROPERTIES
    DEPENDS test_hybrid_beam_regression_np2_run TIMEOUT 60)
  # the output does not depend on the decomposition and the I/O mode
  add_hybrid_particle_compare_test(test_hybrid_beam_compare_decimate
    ${bindir}/test_hybrid_beam_short_run_np1/data
    ${bindir}/test_hybrid_beam_short_run_np2/data
    3 "test_hybrid_beam_short_run_np1;test_hybrid_beam_short_run_np2"
    "field_decimate;fluid_decimate")
  # a decimate that does not divide the 4 cells of a chunk along x stops the run at the start
  file(READ ${HYBRID_CONFIG_DIR}/hybrid/beam.toml beam_toml)
  string(REPLACE "decimate = 2" "decimate = 3" beam_toml "${beam_toml}")
  set(HYBRID_BEAM_DECIMATE_CONFIG ${CMAKE_CURRENT_BINARY_DIR}/config/beam_decimate_rejected.toml)
  file(WRITE ${HYBRID_BEAM_DECIMATE_CONFIG} "${beam_toml}")
  set(name test_hybrid_beam_decimate_rejected)
  set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
  add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
  add_test(
    NAME ${name}
    COMMAND
      ${MPIEXEC} -n 1 $<TARGET_FILE:hybrid_beam> -c ${HYBRID_BEAM_DECIMATE_CONFIG} -t 0.01
  )
  set_tests_properties(${name}
    PROPERTIES
      DEPENDS ${name}_prepare
      LABELS MPI
      PROCESSORS 1
      TIMEOUT 60
      PASS_REGULAR_EXPRESSION "decimate must be positive and divide"
      WORKING_DIRECTORY ${tmpdir}
  )

  # --- di scaling test ---
  # Doubling di, delt and delh is a change of the unit of length and time: velocities, fields and
  # densities stay the same, and the factor two is exact in floating point. So beam_di2.toml must
  # reproduce the beam reference at step 20. This requires the kinetic charge-to-mass ratio c / di
  # (issue #100).
  set(name test_hybrid_beam_di_scaling_np2)
  set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
  add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
  add_test(
    NAME ${name}_run
    COMMAND
      ${MPIEXEC} -n 2 $<TARGET_FILE:hybrid_beam>
      -c ${HYBRID_CONFIG_DIR}/hybrid/beam_di2.toml -t 0.41
  )
  set_tests_properties(${name}_run
    PROPERTIES
      DEPENDS ${name}_prepare
      LABELS MPI
      PROCESSORS 2
      TIMEOUT 120
      WORKING_DIRECTORY ${tmpdir}
  )
  add_hybrid_compare_test(${name}_compare
    ${HYBRID_REFERENCE_DIR}/hybrid/beam
    ${tmpdir}/data
    20 ${name}_run ${HYBRID_REFERENCE_RTOL})
endif()

# prefix of the test names of an example: test_hybrid_<example> for the hybrid model and
# test_hybrid_qntf_<example> for the two-fluid one, so that the models can share example names
function(hybrid_test_prefix variable group example)
  if(group STREQUAL "hybrid")
    set(${variable} test_hybrid_${example} PARENT_SCOPE)
  else()
    set(${variable} test_hybrid_${group}_${example} PARENT_SCOPE)
  endif()
endfunction()

#
# --- Examples with a test configuration ---
#
# Each example runs config/<group>/<example>.toml for steps 0 to 20 with outputs every 4 steps on 1, 2 and 4
# ranks; the restart saves midway at <tsave> and resumes to <tmax>. The runs are compared
# across the decompositions, with the restart, and with the reference in reference/<group>/<example>.
# The configuration fixes the chunk layout, so the result does not depend on the rank count.
#
# The target is <group>_<example>; an optional fifth argument names another one (a variant
# configuration of another example, or a test problem of this directory).
function(add_hybrid_fluid_example_tests group example tmax tsave)
  set(target ${group}_${example})
  if(ARGC GREATER 4)
    set(target ${ARGV4})
  endif()
  set(config ${HYBRID_CONFIG_DIR}/${group}/${example}.toml)
  hybrid_test_prefix(prefix ${group} ${example})
  set(bindir ${CMAKE_CURRENT_BINARY_DIR})

  # run <name> on <nproc> ranks in <rundir> after <depends> with the extra arguments ARGN
  function(add_hybrid_fluid_run name nproc rundir depends)
    add_test(
      NAME ${name}
      COMMAND ${MPIEXEC} -n ${nproc} $<TARGET_FILE:${target}> -c ${config} ${ARGN}
    )
    set_tests_properties(${name}
      PROPERTIES
        DEPENDS "${depends}"
        LABELS MPI
        PROCESSORS ${nproc}
        TIMEOUT 120
        WORKING_DIRECTORY ${rundir}
    )
  endfunction()

  foreach(nproc IN ITEMS 1 2 4)
    set(name ${prefix}_run_np${nproc})
    set(tmpdir ${bindir}/${name})
    add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
    add_hybrid_fluid_run(${name} ${nproc} ${tmpdir} ${name}_prepare -t ${tmax})
  endforeach()

  set(restart ${prefix}_restart_np2)
  set(tmpdir ${bindir}/${restart})
  add_test(NAME ${restart}_prepare
    COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -DSUBDIRS=save,resume -P ${HYBRID_RESET_DIR})
  add_hybrid_fluid_run(${restart}_save 2 ${tmpdir}/save ${restart}_prepare
    -t ${tsave} --save ${tmpdir}/checkpoint)
  add_hybrid_fluid_run(${restart}_resume 2 ${tmpdir}/resume ${restart}_save
    -t ${tmax} --load ${tmpdir}/checkpoint)

  set(run_np1 ${prefix}_run_np1)
  foreach(nproc IN ITEMS 2 4)
    set(run ${prefix}_run_np${nproc})
    add_hybrid_compare_test(${prefix}_compare_decomposition_np${nproc}
      ${bindir}/${run_np1}/data ${bindir}/${run}/data 20 "${run_np1};${run}")
    add_hybrid_history_test(${prefix}_compare_decomposition_history_np${nproc}
      ${bindir}/${run_np1}/data ${bindir}/${run}/data 6 "${run_np1};${run}")
  endforeach()
  add_hybrid_compare_test(${restart}_compare
    ${bindir}/${prefix}_run_np2/data ${tmpdir}/resume/data 20
    "${prefix}_run_np2;${restart}_resume")
  add_hybrid_history_test(${restart}_compare_history
    ${bindir}/${prefix}_run_np2/data ${tmpdir}/resume/data 2
    "${prefix}_run_np2;${restart}_resume")
  add_hybrid_compare_test(${prefix}_regression_np1
    ${HYBRID_REFERENCE_DIR}/${group}/${example} ${bindir}/${run_np1}/data 20 ${run_np1}
    ${HYBRID_REFERENCE_RTOL})
endfunction()

if(TARGET qntf_circular)
  # time step 0.03324820682908495
  add_hybrid_fluid_example_tests(qntf circular 0.68 0.34)
endif()

if(TARGET qntf_riemann1d)
  # time step 9.765625e-4
  add_hybrid_fluid_example_tests(qntf riemann1d 0.0196 0.0098)
endif()

if(TARGET qntf_vortex)
  # time step 2.5e-3
  add_hybrid_fluid_example_tests(qntf vortex 0.0501 0.0251)
  # block averages along x and y of a grid without extent along z
  add_test(NAME test_hybrid_qntf_vortex_decimate
    COMMAND hybrid_check_decimate ${CMAKE_CURRENT_BINARY_DIR}/test_hybrid_qntf_vortex_run_np2/data
      20 4)
  set_tests_properties(test_hybrid_qntf_vortex_decimate PROPERTIES
    DEPENDS test_hybrid_qntf_vortex_run_np2 TIMEOUT 60)
endif()

if(TARGET qntf_mrx)
  # with walls; time step 5.0e-3
  add_hybrid_fluid_example_tests(qntf mrx 0.1001 0.0501)
endif()

# test problem of the electron entropy: a variation in space, carried by the flow
add_executable(hybrid_entropy_wave hybrid_entropy_wave.cpp)
target_link_libraries(hybrid_entropy_wave PRIVATE hybrid)
# time step 2.5e-3
add_hybrid_fluid_example_tests(qntf entropy_wave 0.0501 0.0251 hybrid_entropy_wave)

# test problem of the resistivity, with a fluid and with kinetic ions
add_executable(hybrid_resistive_decay hybrid_resistive_decay.cpp)
target_link_libraries(hybrid_resistive_decay PRIVATE hybrid)
# time step 5.0e-3
add_hybrid_fluid_example_tests(qntf resistive_decay 0.1001 0.0501 hybrid_resistive_decay)
add_hybrid_fluid_example_tests(hybrid resistive_decay_kinetic 0.1001 0.0501 hybrid_resistive_decay)
add_hybrid_fluid_example_tests(hybrid resistive_decay_ab3 0.1001 0.0501 hybrid_resistive_decay)

# the decay rate eta k^2 / (1 + k^2 d_e^2) = 0.19093 with k = 2 pi / 6.4, eta = 0.2 and d_e = 0.1;
# the energy of the perturbation is bw^2 / 4 in each of the 32 cells. The grid and the filter of
# the electric field change the rate by up to 2 %.
add_executable(hybrid_check_decay hybrid_check_decay.cpp)
foreach(example IN ITEMS qntf/resistive_decay hybrid/resistive_decay_kinetic hybrid/resistive_decay_ab3)
  get_filename_component(name ${example} NAME)
  set(name test_hybrid_${name}_rate)
  set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
  add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
  add_test(
    NAME ${name}_run
    COMMAND
      ${MPIEXEC} -n 1 $<TARGET_FILE:hybrid_resistive_decay>
      -c ${HYBRID_CONFIG_DIR}/${example}.toml -t 1.0
  )
  set_tests_properties(${name}_run PROPERTIES
    DEPENDS ${name}_prepare
    LABELS MPI
    PROCESSORS 1
    TIMEOUT 120
    WORKING_DIRECTORY ${tmpdir}
  )
  add_test(NAME ${name} COMMAND hybrid_check_decay ${tmpdir}/data/history.txt 0.08 0.19093 0.03)
  set_tests_properties(${name} PROPERTIES DEPENDS ${name}_run)
endforeach()

if(TARGET hybrid_anisotropy)
  # time step 5.0e-3
  add_hybrid_fluid_example_tests(hybrid anisotropy 0.1001 0.0501)

  # total energy of a firehose instability to t = 20: it changes by 0.04 % with ab3, and by 0.16 %
  # with the numerical dissipation of pcc2
  add_executable(hybrid_check_energy hybrid_check_energy.cpp)
  set(name test_hybrid_anisotropy_energy)
  set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
  add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
  add_test(
    NAME ${name}_run
    COMMAND
      ${MPIEXEC} -n 2 $<TARGET_FILE:hybrid_anisotropy>
      -c ${HYBRID_CONFIG_DIR}/hybrid/anisotropy_energy.toml -t 20.005
  )
  set_tests_properties(${name}_run PROPERTIES
    DEPENDS ${name}_prepare
    LABELS MPI
    PROCESSORS 2
    TIMEOUT 300
    WORKING_DIRECTORY ${tmpdir}
  )
  add_test(NAME ${name} COMMAND hybrid_check_energy ${tmpdir}/data/history.txt 19.99 8.0e-4)
  set_tests_properties(${name} PROPERTIES DEPENDS ${name}_run)
endif()

if(TARGET hybrid_mrx)
  # time step 5.0e-3
  add_hybrid_fluid_example_tests(hybrid mrx 0.1001 0.0501)
  add_hybrid_fluid_example_tests(hybrid mrx_ab3 0.1001 0.0501 hybrid_mrx)

  # the start of the Ohm solver from the last three solutions: 6 or 7 iterations of CG instead of 23
  set(name test_hybrid_mrx_iterations)
  set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
  add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
  add_test(
    NAME ${name}_run
    COMMAND
      ${MPIEXEC} -n 2 $<TARGET_FILE:hybrid_mrx>
      -c ${HYBRID_CONFIG_DIR}/hybrid/mrx_iterations.toml -t 0.1001
  )
  set_tests_properties(${name}_run PROPERTIES
    DEPENDS ${name}_prepare
    LABELS MPI
    PROCESSORS 2
    TIMEOUT 60
    WORKING_DIRECTORY ${tmpdir}
  )
  add_test(NAME ${name} COMMAND ${CMAKE_COMMAND} -E cat ${tmpdir}/data/ohm/step_20.log)
  set_tests_properties(${name} PROPERTIES
    DEPENDS ${name}_run
    PASS_REGULAR_EXPRESSION "iterations=[0-9] converged=true"
  )

  # the resource and load diagnostics and the times of every process, every 5 of 20 steps
  add_executable(hybrid_check_records hybrid_check_records.cpp)
  target_link_libraries(hybrid_check_records PRIVATE hybrid)
  set(name test_hybrid_mrx_records_np4)
  set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
  add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
  add_test(
    NAME ${name}_run
    COMMAND
      ${MPIEXEC} -n 4 $<TARGET_FILE:hybrid_mrx>
      -c ${HYBRID_CONFIG_DIR}/hybrid/mrx_records.toml -t 0.0999
  )
  set_tests_properties(${name}_run PROPERTIES
    DEPENDS ${name}_prepare
    LABELS MPI
    PROCESSORS 4
    TIMEOUT 60
    WORKING_DIRECTORY ${tmpdir}
  )
  add_test(NAME ${name} COMMAND hybrid_check_records ${tmpdir}/data 4 16 4)
  set_tests_properties(${name} PROPERTIES DEPENDS ${name}_run)
endif()

if(TARGET hybrid_shock)
  # time step 5.0e-3
  add_hybrid_fluid_example_tests(hybrid shock 0.1001 0.0501)
  # two-dimensional
  add_hybrid_fluid_example_tests(hybrid shock_ab3 0.1001 0.0501 hybrid_shock)
endif()

if(TARGET hybrid_beam)
  # the beam with a fluid core (generalized hybrid); time step 1.0e-2
  add_hybrid_fluid_example_tests(hybrid beam_fluid 0.2001 0.1001 hybrid_beam)

  # the default scheme, ab3, rejects the fluid core
  file(READ ${HYBRID_CONFIG_DIR}/hybrid/beam_fluid.toml beam_fluid_toml)
  string(REPLACE "  scheme = \"pcc2\"\n" "" beam_fluid_ab3_toml "${beam_fluid_toml}")
  if(beam_fluid_ab3_toml STREQUAL beam_fluid_toml)
    message(FATAL_ERROR "beam_fluid.toml does not set the scheme pcc2 for the ab3 test")
  endif()
  set(HYBRID_BEAM_FLUID_AB3_CONFIG ${CMAKE_CURRENT_BINARY_DIR}/config/beam_fluid_ab3.toml)
  file(WRITE ${HYBRID_BEAM_FLUID_AB3_CONFIG} "${beam_fluid_ab3_toml}")
  set(name test_hybrid_beam_fluid_ab3_rejected)
  set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
  add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
  add_test(
    NAME ${name}
    COMMAND
      ${MPIEXEC} -n 1 $<TARGET_FILE:hybrid_beam> -c ${HYBRID_BEAM_FLUID_AB3_CONFIG} -t 0.01
  )
  set_tests_properties(${name}
    PROPERTIES
      DEPENDS ${name}_prepare
      LABELS MPI
      PROCESSORS 1
      TIMEOUT 60
      PASS_REGULAR_EXPRESSION "\"ab3\" has no ion fluid"
      WORKING_DIRECTORY ${tmpdir}
  )
endif()

#
# --- Other Ohm's law solvers ---
#
# A variant configuration <example>_<variant>.toml selects another Ohm's law solver; it runs on
# 2 ranks to step 20 and must agree with the GS reference of <example> within <rtol>. The
# solvers stop at different residuals, so the outputs cannot be bitwise identical; --fixed-rtol
# keeps the tolerance under HYBRID_COMPARE_EXACT=1.
function(add_hybrid_solver_variant_test group example variant target tmax rtol)
  hybrid_test_prefix(prefix ${group} ${example})
  set(name ${prefix}_${variant}_np2)
  set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
  add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
  add_test(
    NAME ${name}_run
    COMMAND
      ${MPIEXEC} -n 2 $<TARGET_FILE:${target}>
      -c ${HYBRID_CONFIG_DIR}/${group}/${example}_${variant}.toml -t ${tmax}
  )
  set_tests_properties(${name}_run
    PROPERTIES
      DEPENDS ${name}_prepare
      LABELS MPI
      PROCESSORS 2
      TIMEOUT 120
      WORKING_DIRECTORY ${tmpdir}
  )
  add_test(
    NAME ${name}_compare
    COMMAND
      $<TARGET_FILE:hybrid_compare_output> ${HYBRID_REFERENCE_DIR}/${group}/${example} ${tmpdir}/data 20
      --fixed-rtol ${rtol}
  )
  set_tests_properties(${name}_compare PROPERTIES DEPENDS ${name}_run TIMEOUT 60)
endfunction()

# CG with each kind of preconditioner
if(TARGET hybrid_beam)
  # block Gauss-Seidel preconditioner; the default Ohm tolerance 1e-5 sets the agreement
  add_hybrid_solver_variant_test(hybrid beam cg hybrid_beam 0.205 1.0e-5)
endif()

if(TARGET qntf_circular)
  # Gauss-Seidel preconditioner in the red-black ordering
  add_hybrid_solver_variant_test(qntf circular cg qntf_circular 0.68 1.0e-9)
endif()

if(TARGET qntf_riemann1d)
  # Jacobi preconditioner, with the non-periodic boundary
  add_hybrid_solver_variant_test(qntf riemann1d cg qntf_riemann1d 0.0196 1.0e-9)
endif()

# the defaults of the hybrid model, ab3 and CG with the Jacobi preconditioner
if(TARGET hybrid_shock)
  # with a wall and an inflow; the default Ohm tolerance 1e-5 sets the agreement
  add_hybrid_solver_variant_test(hybrid shock_ab3 cg hybrid_shock 0.1001 1.0e-5)
endif()
add_hybrid_solver_variant_test(hybrid resistive_decay_ab3 cg hybrid_resistive_decay 0.1001 1.0e-9)

# PETSc (CG with GAMG by default)
if(PICNIX_ENABLE_PETSC)
  if(TARGET hybrid_beam)
    add_hybrid_solver_variant_test(hybrid beam petsc hybrid_beam 0.205 1.0e-5)
  endif()

  if(TARGET qntf_circular)
    add_hybrid_solver_variant_test(qntf circular petsc qntf_circular 0.68 1.0e-9)
  endif()

  if(TARGET qntf_riemann1d)
    # the PETSc solver rejects the non-periodic domain
    set(name test_hybrid_qntf_riemann1d_petsc_rejected)
    set(tmpdir ${CMAKE_CURRENT_BINARY_DIR}/${name})
    add_test(NAME ${name}_prepare COMMAND ${CMAKE_COMMAND} -DDIR=${tmpdir} -P ${HYBRID_RESET_DIR})
    add_test(
      NAME ${name}
      COMMAND
        ${MPIEXEC} -n 1 $<TARGET_FILE:qntf_riemann1d>
        -c ${HYBRID_CONFIG_DIR}/qntf/riemann1d_petsc.toml -t 0.001
    )
    set_tests_properties(${name}
      PROPERTIES
        DEPENDS ${name}_prepare
        LABELS MPI
        PROCESSORS 1
        TIMEOUT 60
        WILL_FAIL TRUE
        WORKING_DIRECTORY ${tmpdir}
    )
  endif()
endif()
