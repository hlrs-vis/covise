# Organize VIVE plugins in the IDE project tree.
set(PLUGIN_CATEGORY "General")

function(vive_add_project_plugin target)
    vive_add_plugin(${target})
    set_target_properties(${target} PROPERTIES
        FOLDER "VivePlugins/${PLUGIN_CATEGORY}")
endfunction()

add_subdirectory(examples)
add_subdirectory(general)
