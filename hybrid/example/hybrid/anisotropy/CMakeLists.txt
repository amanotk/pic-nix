add_executable(hybrid_anisotropy main.cpp)
set_target_properties(hybrid_anisotropy PROPERTIES OUTPUT_NAME main.out)

target_link_libraries(hybrid_anisotropy PRIVATE hybrid)

file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/config.toml DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/quicklook.py DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/anisotropy-linear-theory.npz DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
