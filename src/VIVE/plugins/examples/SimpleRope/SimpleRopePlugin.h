/* This file is part of COVISE.
   License: LGPL 2+ */

#pragma once

#include "RopeModel.h"
#include <core/vvPlugin.h>
#include <memory>

namespace vive
{
namespace ui { class Owner; class Slider; class SelectionList; }

class SimpleRopePlugin : public vvPlugin
{
public:
    SimpleRopePlugin();
    ~SimpleRopePlugin() override;
    bool init() override;

private:
    void createUI();
    void rebuild();
    void updateSelection();
    void preset(int mode);
    int selectedStrand() const;
    int selectedWire() const;

    RopeModel model;
    std::unique_ptr<ui::Owner> uiOwner;
    ui::Slider *strandPitch = nullptr, *ropePitch = nullptr, *length = nullptr;
    ui::Slider *factor = nullptr, *red = nullptr, *green = nullptr, *blue = nullptr;
    ui::SelectionList *strand = nullptr, *wire = nullptr;
    vsg::ref_ptr<vsg::Group> root;
};
}
