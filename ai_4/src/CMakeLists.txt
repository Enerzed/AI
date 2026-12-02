file(GLOB AI_SRC "*.hpp" "*.cpp")

file(GLOB_RECURSE RESOURCE_FILES 
    ${CMAKE_CURRENT_SOURCE_DIR}/fonts/*
)

add_executable(AI ${AI_SRC})

find_package(Threads REQUIRED)
target_link_libraries(AI PRIVATE Threads::Threads)
target_link_libraries(AI PRIVATE ImGui-SFML::ImGui-SFML)

set(OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/fonts)
add_custom_command(TARGET AI POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    ${CMAKE_CURRENT_SOURCE_DIR}/fonts
    ${OUTPUT_DIR}
)

add_custom_command(TARGET AI POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
    ${CMAKE_CURRENT_SOURCE_DIR}/image.jpg
    ${CMAKE_CURRENT_BINARY_DIR}/Debug
)