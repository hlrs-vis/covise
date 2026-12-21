# VIVE window and channel configuration

VIVE uses the OpenCOVER screen, window, channel and viewport configuration
fields under `VIVE`. Each channel selects a physical screen using
`screenIndex` and a viewport using `viewportIndex`. Each viewport selects a
window using `windowIndex`. Viewport coordinates are normalized, with the
origin at the bottom left. Width and height may also be specified in pixels
when greater than 1.

The following configuration fragment creates two windows. The first contains
two channels side by side and the second contains one channel.

```xml
<VIVE>
  <NumScreens value="3"/>
  <NumWindows value="2"/>
  <NumChannels value="3"/>
  <NumViewports value="3"/>
  <ScreenConfig>
    <Screen name="0" comment="Left" width="1000" height="1000" originX="-500"/>
    <Screen name="1" comment="Right" width="1000" height="1000" originX="500"/>
    <Screen name="2" comment="Other" width="1000" height="1000"/>
  </ScreenConfig>
  <WindowConfig>
    <Window name="0" comment="Split" left="40" top="80" width="1200" height="600" decoration="true"/>
    <Window name="1" comment="Single" left="1280" top="80" width="600" height="600" decoration="true"/>
  </WindowConfig>
  <ChannelConfig>
    <Channel name="0" screenIndex="0" viewportIndex="0" stereoMode="MONO"/>
    <Channel name="1" screenIndex="1" viewportIndex="1" stereoMode="MONO"/>
    <Channel name="2" screenIndex="2" viewportIndex="2" stereoMode="MONO"/>
  </ChannelConfig>
  <ViewportConfig>
    <Viewport name="0" windowIndex="0" left="0" bottom="0" width="0.5" height="1"/>
    <Viewport name="1" windowIndex="0" left="0.5" bottom="0" width="0.5" height="1"/>
    <Viewport name="2" windowIndex="1" left="0" bottom="0" width="1" height="1"/>
  </ViewportConfig>
</VIVE>
```

Channels targeting the same window share a render pass. Direct viewport
rendering and separate left/right eye channels are supported. PBO rendering,
Tridelity composition, and OpenGL stereo compositing are not implemented in
the Vulkan viewer.

To run the viewport conversion tests independently, configure `tests` with
CMake, build it, and run CTest from the build directory. For a graphical
check, load a scene with the configuration above, resize each window
independently, and verify that the split remains aligned and all three views
continue rendering.

## HelloVIVE example plugin

The port of HelloOpenCOVER is in `plugins/examples/HelloVIVE`. Build the
`HelloVIVE` target and enable it with `VIVE.Plugin.HelloVIVE` or include
`HelloVIVE` in the colon-separated `VIVE_PLUGINS` environment variable.
It prints “Hello World” when constructed and “Goodbye” when unloaded.

To add a plugin, create its directory under `plugins` or
`plugins/examples`, add a `CMakeLists.txt` following the HelloVIVE example,
and register the directory with `add_subdirectory` in its parent's
`CMakeLists.txt`. The `vive_add_project_plugin` helper places targets in
the `VivePlugins` IDE folder, using the category set by the parent directory.
