add_executable(hybrid_circular main.cpp)
set_target_properties(hybrid_circular PROPERTIES OUTPUT_NAME main.out)

target_link_libraries(hybrid_circular PRIVATE hybrid)

file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/config.toml DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/quicklook.py DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
