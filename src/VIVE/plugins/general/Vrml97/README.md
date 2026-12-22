# VIVE Vrml97

This plugin connects the existing `coVRML` parser and scene runtime to VSG. The target is enabled when `coVRML` is available in the COVISE build. This normally requires `COVISE_BUILD_COVER` alongside the VIVE build.

Load the `Vrml97` plugin in VIVE. The plugin registers `.wrl`, `.vrml`, `.wrz`, `.wrl.gz`, `.vrml.gz`, `.x3dv`, `.x3dv.gz`, and `.x3dvz` file handlers. Automatic loading uses the `Vrml97` entry in the `[plugin]` section of `filetypes.toml`. Add any additional extensions to that entry as needed.

The adapter supports transforms, groups, switches, indexed surfaces, lines, points, primitive geometry, diffuse colors and image textures, lights, and viewpoint selection. It also registers the TUI and Timesteps nodes, using VIVE's tablet UI and animation manager. VRML scene updates are driven by the VIVE frame clock. The root converts VRML's Y-up coordinates to VIVE's Z-up coordinates.

Other plugins can link `Vrml97VIVE` and include `Vrml97VIVE/Vrml97VIVE.h` and `Vrml97VIVE/ViewerVSG.h` from the installed headers. Call `vive::registerVrml97Nodes()` after initializing the VRML system and before loading scenes. `ViewerVSG` can then be used with a `vrml::VrmlScene` and a VSG group.

The port is incomplete. Text, backgrounds, fog, texture transforms, audio, movie textures, sensor interaction, and OpenCOVER-specific nodes do not have VIVE implementations yet. Light attenuation, shader parameter binding for TUI sliders, and material properties beyond diffuse color and transparency are not mapped. Navigation and viewpoint behavior need runtime verification.

For a basic smoke test, load `examples/animated.wrl`, check that the box rotates, and select the named viewpoint in the view options menu. Load a second world and unload each in turn to check independent cleanup.
