if(TARGET coVRML)
    set(vrml_headers Vrml97VIVEExport.h Vrml97VIVE.h ViewerVSG.h
        VrmlNodeTUI.h VrmlNodeTimesteps.h)
    add_covise_library(Vrml97VIVE SHARED ${vrml_headers}
        Vrml97VIVE.cpp ViewerVSG.cpp VrmlNodeTUI.cpp VrmlNodeTimesteps.cpp)
    target_include_directories(Vrml97VIVE PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<BUILD_INTERFACE:${COVISEDIR}/src/OpenCOVER>)
    target_link_libraries(Vrml97VIVE vvCore coVRML coOpenVRUI coVSGVRUI ${COVISE_VRBCLIENT_LIBRARY}
        ${COVISE_CONFIG_LIBRARY} ${COVISE_UTIL_LIBRARY} ${EXTRA_LIBS})
    covise_install_target(Vrml97VIVE)
    covise_install_headers(Vrml97VIVE ${vrml_headers})

    set(HEADERS Vrml97PluginVIVE.h SystemVIVE.h)
    set(SOURCES Vrml97PluginVIVE.cpp SystemVIVE.cpp)
    vive_add_project_plugin(Vrml97PluginVIVE)
    target_link_libraries(Vrml97PluginVIVE Vrml97VIVE)
    set_target_properties(Vrml97PluginVIVE PROPERTIES OUTPUT_NAME Vrml97)
else()
    message(STATUS "VIVE Vrml97 plugin requires the coVRML target")
endif()
