#include "ClipUIManager.h"

#include <cover/coVRPluginSupport.h>
#include <cover/ui/Button.h>
#include <cover/ui/Group.h>
#include <cover/ui/Label.h>
#include <cover/ui/Menu.h>
#include <cover/ui/Slider.h>
#include <cover/ui/View.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>

using namespace opencover;

ClipUIManager::ClipUIManager(Callbacks cbs)
    : ui::Owner("ClipUI", cover->ui)
    , m_cbs(std::move(cbs))
{
    init();
}

void ClipUIManager::init()
{
    m_menu = new ui::Menu("ClipMenu", this);
    m_menu->setText("Clip objects");

    m_group = new ui::Group(m_menu, "ClipObjects");
    m_group->setText("Cut holes with boxes");

    // the mode buttons auto-toggle themselves on press (the UI layer flips
    // the state and then calls the callback); the callback forwards the
    // press to the plugin, which re-asserts all button states from the new
    // mode via setMode()
    m_targetBtn = new ui::Button(m_group, "PickTarget");
    m_targetBtn->setText("Pick target (e.g. terrain)");
    m_targetBtn->setCallback([this](bool state)
        { m_cbs.modeButton(ClipMode::PickTarget, state); });

    m_boxBtn = new ui::Button(m_group, "BoxFromObject");
    m_boxBtn->setText("Box from picked object");
    m_boxBtn->setCallback([this](bool state)
        { m_cbs.modeButton(ClipMode::BoxFromObject, state); });

    // toggle: while enabled, every click on an object drops a box at the
    // hit point (bottom-anchored). Untoggle when done. Works in VR and on
    // the tablet - each trigger press is one box.
    m_addBoxBtn = new ui::Button(m_group, "AddBox");
    m_addBoxBtn->setText("Add box at hit point (toggle)");
    m_addBoxBtn->setCallback([this](bool state)
        { m_cbs.modeButton(ClipMode::AddBoxAtHit, state); });

    m_removeBoxBtn = new ui::Button(m_group, "RemoveLastBox");
    m_removeBoxBtn->setText("Remove last box");
    m_removeBoxBtn->setCallback([this](bool state)
        { m_cbs.removeBox(state); });

    m_showBoxesBtn = new ui::Button(m_group, "ShowBoxes");
    m_showBoxesBtn->setText("Show box ghosts");
    m_showBoxesBtn->setState(true);
    m_showBoxesBtn->setCallback([this](bool state)
        { m_cbs.boxesVisible(state); });

    m_clearBtn = new ui::Button(m_group, "Clear");
    m_clearBtn->setText("Clear all");
    m_clearBtn->setCallback([this](bool state)
        { m_cbs.clearAll(state); });

    // resize box: the sliders track the clip box currently selected with the
    // Selection plugin (the ghosts are pickable even when hidden). Select a
    // box and drag a slider - the plugin resizes the box around its center
    // and the cut follows on the next frame. Sliders (unlike EditFields)
    // work in the VR and tablet UIs, which have no keyboard; the upper bound
    // expands automatically when a bigger box is selected or resized.
    // Dragging one axis reports the full X/Y/Z triple (the other axes keep
    // their slider values), so the plugin does not need per-axis state.
    m_boxSizeLabel = new ui::Label(m_group, "BoxSizeLabel");
    m_boxSizeLabel->setText("Box size (select a box)  X  Y  Z");
    auto makeSizeSlider = [this](const char *name)
    {
        auto *s = new ui::Slider(m_group, name);
        s->setBounds(0.0, 256.0);
        s->setValue(0.0);
        s->setCallback([this, s](double value, bool)
            {
                // keep the box non-degenerate
                if (value <= 0.0)
                {
                    value = 1e-3;
                    s->setValue(value);
                }
                m_cbs.boxSizeDrag(
                    nullptr,
                    osg::Vec3(m_boxSizeX->value(), m_boxSizeY->value(), m_boxSizeZ->value()));
            });
        return s;
    };
    m_boxSizeX = makeSizeSlider("BoxSizeX");
    m_boxSizeY = makeSizeSlider("BoxSizeY");
    m_boxSizeZ = makeSizeSlider("BoxSizeZ");

    m_statusLabel = new ui::Label(m_group, "Status");
    m_statusLabel->setText("Targets: (none) | Boxes: 0");

    auto *loadSetupBtn = new ui::Button(m_group, "LoadSetup");
    loadSetupBtn->setText("Apply setup from config");
    loadSetupBtn->setCallback([this](bool state)
        { m_cbs.loadSetup(state); });

    // persist the current targets + boxes into the plugin config (and, for a
    // file-loaded main object, its .cover sidecar) so the setup survives
    // restarts; the counterpart of "Apply setup from config"
    m_saveBtn = new ui::Button(m_group, "SaveSetup");
    m_saveBtn->setText("Save current setup");
    m_saveBtn->setCallback([this](bool state)
        { m_cbs.saveSetup(state); });
}

void ClipUIManager::setMode(ClipMode m)
{
    m_targetBtn->setState(m == ClipMode::PickTarget);
    m_boxBtn->setState(m == ClipMode::BoxFromObject);
    m_addBoxBtn->setState(m == ClipMode::AddBoxAtHit);
}

void ClipUIManager::setBoxesVisible(bool visible)
{
    m_showBoxesBtn->setState(visible);
}

void ClipUIManager::setStatusLabel(const std::string &text)
{
    m_statusLabel->setText(text);
}

void ClipUIManager::setBoxSizeSliders(const osg::Vec3 &size)
{
    ui::Slider *sliders[3] = { m_boxSizeX, m_boxSizeY, m_boxSizeZ };
    for (int axis = 0; axis < 3; ++axis)
    {
        const double s = axis == 0 ? size.x() : (axis == 1 ? size.y() : size.z());
        ui::Slider *sl = sliders[axis];
        // widen the slider's range if the box is (or becomes) bigger than
        // its current upper bound, so the value is never clamped out of sight
        if (s > sl->max())
            sl->setBounds(0.0, std::ceil(std::max(2.0 * s, 256.0)));
        sl->setValue(s);
    }
}
