set(HEADERS SimpleRopePlugin.h RopeModel.h)
set(SOURCES SimpleRopePlugin.cpp RopeModel.cpp)

# OpenCOVER also defines a SimpleRope target in the same build.
vive_add_project_plugin(SimpleRopeVIVE)
set_target_properties(SimpleRopeVIVE PROPERTIES OUTPUT_NAME SimpleRope)
