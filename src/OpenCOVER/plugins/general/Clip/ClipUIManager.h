#pragma once

#include <cover/ui/Owner.h>
#include <osg/Vec3>

#include <functional>

#include "ClipShared.h"

namespace opencover::ui
{
class Button;
class Group;
class Label;
class Menu;
class Slider;
}

class ClipBoxNode;

// ---------------------------------------------------------------------------
// ClipUIManager: the plugin's whole UI (menu, buttons, status label, box size
// sliders). Owns nothing about the scene - everything scene-related is
// reported back to the ClipPlugin through the callbacks, which keeps the
// manager free of OSG scene knowledge (ClipBoxNode is referenced by pointer
// only).
//
// Mode buttons auto-toggle themselves on press (the UI layer flips the state
// and then calls the callback); the manager just mirrors the active mode back
// into the button states from setMode() after each transition.
//
// NOTE: the ui owner name is "ClipUI" - "Clip" is already taken by the
// ClipPlugin itself, and ui::Owner asserts on duplicate names per parent.
// ---------------------------------------------------------------------------
class ClipUIManager : public opencover::ui::Owner
{
public:
    struct Callbacks
    {
        // click actions (the bool is the button's new state, unused)
        using ButtonCallback = std::function<void(bool)>;

        // PickTarget / BoxFromObject / AddBoxAtHit button toggles
        using ModeButtonCallback = std::function<void(ClipMode, bool)>;

        // the selected box's X/Y/Z size slider was dragged (or the whole
        // triple is re-read when the user changes one axis)
        using BoxSizeDragCallback = std::function<void(ClipBoxNode *, const osg::Vec3 &)>;

        explicit Callbacks(
            ModeButtonCallback onModeButton,
            ButtonCallback onRemoveBox,
            ButtonCallback onClearAll,
            ButtonCallback onLoadSetup,
            ButtonCallback onSaveSetup,
            ButtonCallback onBoxesVisible,
            BoxSizeDragCallback onBoxSizeDrag)
            : modeButton(std::move(onModeButton))
            , removeBox(std::move(onRemoveBox))
            , clearAll(std::move(onClearAll))
            , loadSetup(std::move(onLoadSetup))
            , saveSetup(std::move(onSaveSetup))
            , boxesVisible(std::move(onBoxesVisible))
            , boxSizeDrag(std::move(onBoxSizeDrag))
        {
        }

        ModeButtonCallback modeButton;
        ButtonCallback removeBox;
        ButtonCallback clearAll;
        ButtonCallback loadSetup;
        ButtonCallback saveSetup;
        ButtonCallback boxesVisible;
        BoxSizeDragCallback boxSizeDrag;
    };

    explicit ClipUIManager(Callbacks cbs);

    // activate/deactivate the mode buttons (keeps their state in sync with
    // the plugin's current mode)
    void setMode(ClipMode m);
    void setBoxesVisible(bool visible);
    // update the status label (raw text; the plugin formats it, e.g. the
    // "Targets: ... | Boxes: N" line or an error message)
    void setStatusLabel(const std::string &text);
    // set the X/Y/Z size slider values (widens the slider range
    // automatically if a value exceeds the current upper bound).
    // Programmatic setValue() never fires the slider callbacks, so this is
    // side-effect free; the plugin uses it both to sync the selected box and
    // to park the sliders at the default size when no box is selected.
    void setBoxSizeSliders(const osg::Vec3 &size);

private:
    void init();

    Callbacks m_cbs;

    opencover::ui::Menu *m_menu = nullptr;
    opencover::ui::Group *m_group = nullptr;
    opencover::ui::Button *m_targetBtn = nullptr;
    opencover::ui::Button *m_boxBtn = nullptr;
    opencover::ui::Button *m_addBoxBtn = nullptr;
    opencover::ui::Button *m_removeBoxBtn = nullptr;
    opencover::ui::Button *m_clearBtn = nullptr;
    opencover::ui::Button *m_saveBtn = nullptr;
    opencover::ui::Button *m_showBoxesBtn = nullptr;
    opencover::ui::Label *m_statusLabel = nullptr;

    // resize box: numeric world size (X/Y/Z) of the currently selected box,
    // as draggable sliders (VR, tablet and desktop). The sliders track the
    // box selected with the Selection plugin; dragging one reports the full
    // X/Y/Z triple to the plugin, which resizes that box (center kept
    // fixed). The range expands automatically if the tracked box is bigger
    // than the slider's current upper bound.
    opencover::ui::Label *m_boxSizeLabel = nullptr;
    opencover::ui::Slider *m_boxSizeX = nullptr;
    opencover::ui::Slider *m_boxSizeY = nullptr;
    opencover::ui::Slider *m_boxSizeZ = nullptr;
};
