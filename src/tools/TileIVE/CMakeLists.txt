cmake_minimum_required(VERSION 3.16)
project(ive_tiler LANGUAGES CXX)

find_package(OpenSceneGraph REQUIRED COMPONENTS osg osgDB)

add_executable(ive_tiler ive_tiler.cpp)
target_compile_features(ive_tiler PRIVATE cxx_std_17)
target_include_directories(ive_tiler PRIVATE ${OPENSCENEGRAPH_INCLUDE_DIRS})
target_link_libraries(ive_tiler PRIVATE ${OPENSCENEGRAPH_LIBRARIES})
