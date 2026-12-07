USING(OSC)

set(TUIO_HEADERS
  TUIO/TuioBlob.h
  TUIO/TuioClient.h
  TUIO/TuioContainer.h
  TUIO/TuioCursor.h
  TUIO/TuioDispatcher.h
  TUIO/TuioListener.h
  TUIO/TuioObject.h
  TUIO/TuioPoint.h
  TUIO/TuioTime.h
  TUIO/UdpReceiver.h
  TUIO/OscReceiver.h
  TUIO/LibExport.h
)
set(TUIO_SOURCES
  TUIO/TuioBlob.cpp
  TUIO/TuioClient.cpp
  TUIO/TuioContainer.cpp
  TUIO/TuioCursor.cpp
  TUIO/TuioDispatcher.cpp
  TUIO/TuioObject.cpp
  TUIO/TuioPoint.cpp
  TUIO/TuioTime.cpp
  TUIO/UdpReceiver.cpp
  TUIO/OscReceiver.cpp
)

add_covise_library(CoverTUIO SHARED ${TUIO_HEADERS} ${TUIO_SOURCES})
target_link_libraries(CoverTUIO coOpenCOVER ${OPENSCENEGRAPH_LIBRARIES} ${CMAKE_THREAD_LIBS_INIT} ${OSC_LIBRARIES})
target_include_directories(CoverTUIO PUBLIC ${OSC_INCLUDE_DIRS})
if(WIN32)
  target_link_libraries(CoverTUIO winmm)
endif()
target_compile_definitions(CoverTUIO PRIVATE LIB_EXPORT)
covise_install_target(CoverTUIO)

cover_add_plugin(Tuio TuioPlugin.cpp)
target_link_libraries(Tuio CoverTUIO CoverMultitouch)
