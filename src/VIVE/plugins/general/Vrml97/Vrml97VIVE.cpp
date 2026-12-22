#include "Vrml97VIVE.h"
#include "VrmlNodeTUI.h"
#include "VrmlNodeTimesteps.h"
#include <vrml97/vrml/VrmlNamespace.h>
#include <mutex>

namespace vive
{
void registerVrml97Nodes()
{
    static std::once_flag once;
    std::call_once(once, [] {
        vrml::VrmlNamespace initializeBuiltins;
        using vrml::VrmlNamespace;
        using vrml::VrmlNode;
        VrmlNamespace::addBuiltIn(VrmlNode::defineType<VrmlNodeTUIProgressBar>());
        VrmlNamespace::addBuiltIn(VrmlNode::defineType<VrmlNodeTUITab>());
        VrmlNamespace::addBuiltIn(VrmlNode::defineType<VrmlNodeTUITabFolder>());
        VrmlNamespace::addBuiltIn(VrmlNode::defineType<VrmlNodeTUIButton>());
        VrmlNamespace::addBuiltIn(VrmlNode::defineType<VrmlNodeTUIToggleButton>());
        VrmlNamespace::addBuiltIn(VrmlNode::defineType<VrmlNodeTUIFrame>());
        VrmlNamespace::addBuiltIn(VrmlNode::defineType<VrmlNodeTUISplitter>());
        VrmlNamespace::addBuiltIn(VrmlNode::defineType<VrmlNodeTUIListBox>());
        VrmlNamespace::addBuiltIn(VrmlNode::defineType<VrmlNodeTUIMap>());
        VrmlNamespace::addBuiltIn(VrmlNode::defineType<VrmlNodeTUIComboBox>());
        VrmlNamespace::addBuiltIn(VrmlNode::defineType<VrmlNodeTUISlider>());
        VrmlNamespace::addBuiltIn(VrmlNode::defineType<VrmlNodeTUIFloatSlider>());
        VrmlNamespace::addBuiltIn(VrmlNode::defineType<VrmlNodeTUILabel>());
        VrmlNamespace::addBuiltIn(VrmlNode::defineType<VrmlNodeTimesteps>());
    });
}
}
