SET(HEADERS
  Clip.h
  ClipBoxNode.h
  ClipShared.h
  ClipUIManager.h
  utils.h
)
SET(SOURCES
  Clip.cpp
  ClipBoxNode.cpp
  ClipUIManager.cpp
  utils.cpp
)

cover_add_plugin(Clip)

file(GLOB_RECURSE ClipShaders CONFIGURE_DEPENDS
  "${CMAKE_SOURCE_DIR}/share/covise/shaders/cover/plugins/Clip/*.vert"
  "${CMAKE_SOURCE_DIR}/share/covise/shaders/cover/plugins/Clip/*.frag"
)

set(CLIP_SHADER_REL_DIR "share/covise/shaders/cover/plugins/Clip")

set(CLIP_SHADER_REL_LIST "")
foreach(shader_file IN LISTS ClipShaders)
  file(RELATIVE_PATH rel_path "${CMAKE_SOURCE_DIR}" "${shader_file}")
  list(APPEND CLIP_SHADER_REL_LIST "${rel_path}")
endforeach()

# stage into the build tree for running directly from the build directory.
# configure_file(COPYONLY) alone would run only at configure time, and
# cover_add_plugin is a macro (no directory scope of its own), so a
# POST_BUILD command on Clip would not be scoped here. A custom command
# output listed in the target's sources makes the .so depend on it: the
# copy re-runs only when a shader file changes.
set(CLIP_SHADER_STAMP "${CMAKE_CURRENT_BINARY_DIR}/clip_shaders_staged.stamp")
add_custom_command(
  OUTPUT ${CLIP_SHADER_STAMP}
  COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/${CLIP_SHADER_REL_DIR}"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ClipShaders}
          "${CMAKE_BINARY_DIR}/${CLIP_SHADER_REL_DIR}"
  COMMAND ${CMAKE_COMMAND} -E touch ${CLIP_SHADER_STAMP}
  DEPENDS ${ClipShaders}
  COMMENT "Staging Clip shaders into the build tree"
)
target_sources(Clip PRIVATE ${CLIP_SHADER_STAMP})

list(JOIN CLIP_SHADER_REL_LIST ";" CLIP_SHADER_REL_LIST)

set(GENERATED_SHADER_HEADER "${CMAKE_BINARY_DIR}/generated/ClipShaderConfig.h")
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/ClipShaderConfig.h.in"
  "${GENERATED_SHADER_HEADER}"
  @ONLY
)

target_sources(Clip PRIVATE ${ClipShaders})
target_include_directories(Clip PRIVATE "${CMAKE_BINARY_DIR}/generated")

# Install shaders into the packaging/install prefix
install(FILES ${ClipShaders}
  DESTINATION "${CLIP_SHADER_REL_DIR}"
)
