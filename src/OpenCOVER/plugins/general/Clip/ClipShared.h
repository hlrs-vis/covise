#pragma once

// constants shared between Clip.cpp, ClipUIManager.cpp and the plugin headers

// pick mode of the Clip UI: what the next selection will do (owned by the
// plugin, mirrored into the mode buttons by ClipUIManager)
enum class ClipMode
{
    None,
    PickTarget,
    BoxFromObject,
    AddBoxAtHit // toggle: each click drops a box at the hit point
};

namespace clip
{
// default size (width, height, depth) of a manually placed box, in scene
// units (used by ClipPlugin::addBoxAt and to park the size sliders when no
// box is selected)
constexpr float DEFAULT_BOX_SIZE[3] = {10.0f, 2.0f, 10.0f};
}
