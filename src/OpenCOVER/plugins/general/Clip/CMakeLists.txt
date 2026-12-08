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

  # Stage into build tree for running directly from the build directory
  configure_file("${shader_file}" "${CMAKE_BINARY_DIR}/${rel_path}" COPYONLY)
endforeach()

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
