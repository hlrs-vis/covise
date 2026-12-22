/* This file is part of COVISE.

   You can use it under the terms of the GNU Lesser General Public License
   version 2.1 or later, see lgpl-2.1.txt.

 * License: LGPL 2+ */

//
//  Vrml 97 library
//  Copyright (C) 1998 Chris Morley
//
//  %W% %G%
//  VrmlNodeTUIElement.cpp

#ifdef _WIN32
#if (_MSC_VER >= 1300) && !(defined(MIDL_PASS) || defined(RC_INVOKED))
#define POINTER_64 __ptr64
#else
#define POINTER_64
#endif
#include <winsock2.h>
#include <windows.h>
#endif

#include <util/unixcompat.h>
#ifdef _WIN32
#define strcasecmp _stricmp
#else
#include <strings.h>
#endif
#include <vrml97/vrml/VrmlNodeType.h>
#include <vrml97/vrml/VrmlScene.h>
#include <vrml97/vrml/Viewer.h>
#include <vrml97/vrml/System.h>
#include "VrmlNodeTUI.h"
#include <core/vvTui.h>

#include <string>


using std::cerr;
using std::endl;

std::list<vvTUIElement *> VrmlTUIElements;
list<vvTUITab *> VrmlNodeTUITab::VrmlTUITabs;
list<vvTUITabFolder *> VrmlNodeTUITabFolder::VrmlTUITabFolders;
list<vvTUIFrame *> VrmlNodeTUIFrame::VrmlTUIFrames;

void VrmlNodeTUIElement::initFields(VrmlNodeTUIElement *node, VrmlNodeType *t)
{
    VrmlNodeChild::initFields(node, t);
    initFieldsHelper(node, t, 
        exposedField("elementName", &VrmlNodeTUIElement::d_elementName, [node](auto f){
            if(node->d_TUIElement != NULL)
            {
                node->d_TUIElement->setLabel(node->d_elementName.get());
            }
        }),
        exposedField("parent", &VrmlNodeTUIElement::d_parent),
        exposedField("shaderParam", &VrmlNodeTUIElement::d_shaderParam),
        exposedField("pos", &VrmlNodeTUIElement::d_pos, [node](auto f){
            if(node->d_TUIElement != NULL)
            {
                node->d_TUIElement->setPos((int)node->d_pos.x(), (int)node->d_pos.y());
            }
        }),
        exposedField("shared", &VrmlNodeTUIElement::d_shared));
}

const char *VrmlNodeTUIElement::typeName() 
{
    return "TUIElement";
}

VrmlNodeTUIElement::VrmlNodeTUIElement(VrmlScene *scene, const std::string &name)
: VrmlNodeChild(scene, name == "" ? typeName() : name)
, d_elementName("")
, d_parent("")
, d_shaderParam("")
, d_pos(0, 0)
, d_shared(false)
, d_TUIElement(NULL)
{
    setModified();
}

VrmlNodeTUIElement::VrmlNodeTUIElement(const VrmlNodeTUIElement& n)
: VrmlNodeChild(n)
, d_elementName(n.d_elementName)
, d_parent(n.d_parent)
, d_shaderParam(n.d_shaderParam)
, d_pos(n.d_pos)
, d_shared(n.d_shared)
, d_TUIElement(NULL)
{
}

VrmlNodeTUIElement::~VrmlNodeTUIElement()
{
	VrmlTUIElements.remove(d_TUIElement);
    delete d_TUIElement;
}

void VrmlNodeTUIElement::render(Viewer *)
{
    if (isModified())
    {
      /*  if (d_TUIElement != NULL)
        {
            d_TUIElement->setPos((int)d_pos.x(), (int)d_pos.y());
        }*/
        clearModified();
    }
    // the elements are created in subclasses
}

VrmlNodeTUIElement *VrmlNodeTUIElement::toTUIElement() const
{
    return (VrmlNodeTUIElement *)this;
}

void VrmlNodeTUIElement::eventIn(double timeStamp,
                                 const char *eventName,
                                 const VrmlField *fieldValue)
{
    setModified();
    VrmlNode::eventIn(timeStamp, eventName, fieldValue);
    if(d_TUIElement != NULL)
    {
        if(strcmp(eventName, "elementName") == 0)
        {
            d_TUIElement->setLabel(d_elementName.get());
        }
        if (strcmp(eventName, "pos") == 0)
        {
            d_TUIElement->setPos((int)d_pos.x(), (int)d_pos.y());
        }
    }
}

int VrmlNodeTUIElement::getID(const char *name)
{
	for(const auto &it: VrmlTUIElements)
    {
        if (it->getName() == name)
        {
            return it->getID();
        }
    }
    return vvTui::instance()->mainFolder->getID();
}

//
//
//
// TAB
//
//
//

void VrmlNodeTUITab::initFields(VrmlNodeTUITab *node, vrml::VrmlNodeType *t)
{
    VrmlNodeTUIElement::initFields(node, t);
    initFieldsHelper(node, t, 
        eventInCallBack<VrmlSFTime>("activate", [node](auto f){
            ((vvTUITab *)node->d_TUIElement)->setVal(true);
        }),
        eventInCallBack<VrmlSFTime>("set_activate", [node](auto f){
            ((vvTUITab *)node->d_TUIElement)->setVal(true);
        }));

    if(t)
    {
        t->addEventOut("touchTime", VrmlField::SFTIME);
        t->addEventOut("deactivateTime", VrmlField::SFTIME);
    }
}

const char *VrmlNodeTUITab::typeName() 
{
    return "TUITab";
}


VrmlNodeTUITab::VrmlNodeTUITab(VrmlScene *scene)
    : VrmlNodeTUIElement(scene, typeName())
{
}

VrmlNodeTUITab::VrmlNodeTUITab(const VrmlNodeTUITab& n)
    : VrmlNodeTUIElement(n)
{
}

VrmlNodeTUITab::~VrmlNodeTUITab()
{
    VrmlTUITabs.remove(static_cast<vvTUITab *>(d_TUIElement));
}

void VrmlNodeTUITab::tabletPressEvent(vvTUIElement *)
{
    double timeStamp = System::the->time();
    d_touchTime.set(timeStamp);
    eventOut(timeStamp, "touchTime", d_touchTime);
}

void VrmlNodeTUITab::tabletReleaseEvent(vvTUIElement *)
{
    double timeStamp = System::the->time();
    d_deactivateTime.set(timeStamp);
    eventOut(timeStamp, "deactivateTime", d_deactivateTime);
}

void VrmlNodeTUITab::render(Viewer *viewer)
{
    if (isModified())
    {
        list<vvTUITab *>::iterator tuiListIter;
        int found = -1;
        for (tuiListIter = VrmlTUITabs.begin(); tuiListIter != VrmlTUITabs.end(); tuiListIter++)
            if ((found = strcmp((*tuiListIter)->getName().c_str(), d_elementName.get())) >= 0)
                break;

        if (found != 0)
        {
            if (d_TUIElement == NULL)
            {
                vvTUITab *d_TUITab = new vvTUITab(d_elementName.get(), getID(d_parent.get()));
                if ((found > 0) || (tuiListIter == VrmlTUITabs.end()))
                    VrmlTUITabs.insert(tuiListIter, d_TUITab);
                else
                    VrmlTUITabs.insert(++tuiListIter, d_TUITab);
                d_TUIElement = (vvTUIElement *)d_TUITab;
                d_TUIElement->setEventListener(this);
                VrmlTUIElements.push_back(d_TUIElement);
                d_TUIElement->setPos((int)d_pos.x(), (int)d_pos.y());
            }

            VrmlNodeTUIElement::render(viewer);
        }
        clearModified();
    }
    // the elements are created in subclasses
}

//
//
//
// ProgressBar
//
//
//

void VrmlNodeTUIProgressBar::initFields(VrmlNodeTUIProgressBar *node, vrml::VrmlNodeType *t)
{
    VrmlNodeTUIElement::initFields(node, t);
    initFieldsHelper(node, t, 
        exposedField("max", &VrmlNodeTUIProgressBar::d_max),
        exposedField("value", &VrmlNodeTUIProgressBar::d_value));
}

const char *VrmlNodeTUIProgressBar::typeName() 
{
    return "TUIProgressBar";
}

VrmlNodeTUIProgressBar::VrmlNodeTUIProgressBar(VrmlScene *scene)
    : VrmlNodeTUIElement(scene, typeName())
    , d_max(100)
    , d_value(0)
{
}
VrmlNodeTUIProgressBar::VrmlNodeTUIProgressBar(const VrmlNodeTUIProgressBar& n)
    : VrmlNodeTUIElement(n)
    , d_max(n.d_max)
    , d_value(n.d_value)
{
}

void VrmlNodeTUIProgressBar::tabletPressEvent(vvTUIElement *)
{
}

void VrmlNodeTUIProgressBar::tabletReleaseEvent(vvTUIElement *)
{
}

void VrmlNodeTUIProgressBar::render(Viewer *viewer)
{
    if (isModified())
    {
        if (d_TUIElement == NULL)
        {
            d_TUIElement = (vvTUIElement *)new vvTUIProgressBar(d_elementName.get(), getID(d_parent.get()));
            d_TUIElement->setEventListener(this);
            VrmlTUIElements.push_back(d_TUIElement);
            d_TUIElement->setPos((int)d_pos.x(), (int)d_pos.y());
            vvTUIProgressBar *pb = (vvTUIProgressBar *)d_TUIElement;
            pb->setMax(d_max.get());
            pb->setValue(d_value.get());
        }
        VrmlNodeTUIElement::render(viewer);
        clearModified();
    }
    // the elements are created in subclasses
}

//
//
//
// TABFolder
//
//
//

void VrmlNodeTUITabFolder::initFields(VrmlNodeTUITabFolder *node, vrml::VrmlNodeType *t)
{
    VrmlNodeTUIElement::initFields(node, t);
}

const char *VrmlNodeTUITabFolder::typeName() 
{
    return "TUITabFolder";
}


VrmlNodeTUITabFolder::VrmlNodeTUITabFolder(VrmlScene *scene)
    : VrmlNodeTUIElement(scene, typeName())
{
}
VrmlNodeTUITabFolder::VrmlNodeTUITabFolder(const VrmlNodeTUITabFolder& n)
    : VrmlNodeTUIElement(n)
{
}

VrmlNodeTUITabFolder::~VrmlNodeTUITabFolder()
{
    VrmlTUITabFolders.remove(static_cast<vvTUITabFolder *>(d_TUIElement));
}

void VrmlNodeTUITabFolder::tabletPressEvent(vvTUIElement *)
{
}

void VrmlNodeTUITabFolder::tabletReleaseEvent(vvTUIElement *)
{
}

void VrmlNodeTUITabFolder::render(Viewer *viewer)
{
    if (isModified())
    {
        list<vvTUITabFolder *>::iterator tuiListIter;
        int found = -1;
        for (tuiListIter = VrmlTUITabFolders.begin(); tuiListIter != VrmlTUITabFolders.end(); tuiListIter++)
            if ((found = strcmp((*tuiListIter)->getName().c_str(), d_elementName.get())) >= 0)
                break;

        if (found != 0)
        {
            if (d_TUIElement == NULL)
            {
                vvTUITabFolder *d_TUITabFolder = new vvTUITabFolder(d_elementName.get(), getID(d_parent.get()));
                if ((found > 0) || (tuiListIter == VrmlTUITabFolders.end()))
                    VrmlTUITabFolders.insert(tuiListIter, d_TUITabFolder);
                else
                    VrmlTUITabFolders.insert(++tuiListIter, d_TUITabFolder);
                d_TUIElement = (vvTUIElement *)d_TUITabFolder;

                d_TUIElement->setEventListener(this);
                VrmlTUIElements.push_back(d_TUIElement);
            }
            d_TUIElement->setPos((int)d_pos.x(), (int)d_pos.y());
            VrmlNodeTUIElement::render(viewer);
        }
        clearModified();
    }
    // the elements are created in subclasses
}

//
//
//
// BUTTON
//
//
//

void VrmlNodeTUIButton::initFields(VrmlNodeTUIButton *node, vrml::VrmlNodeType *t)
{
    VrmlNodeTUIElement::initFields(node, t);
    if(t)
    {
        t->addEventOut("touchTime", VrmlField::SFTIME);
        t->addEventOut("releaseTime", VrmlField::SFTIME); 
    }
}

const char *VrmlNodeTUIButton::typeName() 
{
    return "TUIButton";
}

VrmlNodeTUIButton::VrmlNodeTUIButton(VrmlScene *scene)
    : VrmlNodeTUIElement(scene, typeName())
    , d_touchTime(0.0)
{
}
VrmlNodeTUIButton::VrmlNodeTUIButton(const VrmlNodeTUIButton& n)
    : VrmlNodeTUIElement(n)
    , d_touchTime(n.d_touchTime)
{
}

void VrmlNodeTUIButton::tabletPressEvent(vvTUIElement *)
{
    double timeStamp = System::the->time();
    d_touchTime.set(timeStamp);
    eventOut(timeStamp, "touchTime", d_touchTime);
    if(d_shared.get() && sharedTouch)
    {
        sharedTouch->push();
    }
}

void VrmlNodeTUIButton::tabletReleaseEvent(vvTUIElement *)
{
    double timeStamp = System::the->time();
    d_releaseTime.set(timeStamp);
    eventOut(timeStamp, "releaseTime", d_releaseTime);
    if(d_shared.get() && sharedRelease)
    {
        sharedRelease->push();
    }
}

void VrmlNodeTUIButton::render(Viewer *viewer)
{
    if (isModified())
    {
        if (d_TUIElement == NULL)
        {
            d_TUIElement = (vvTUIElement *)new vvTUIButton(d_elementName.get(), getID(d_parent.get()));
            d_TUIElement->setEventListener(this);
            VrmlTUIElements.push_back(d_TUIElement);
            d_TUIElement->setPos((int)d_pos.x(), (int)d_pos.y());
        }
        VrmlNodeTUIElement::render(viewer);
        clearModified();
    }
    if (strcmp(d_elementName.get(), "") != 0 && strcmp(d_parent.get(), "") != 0 && sharedTouch == nullptr)
    {
        std::string sName = d_parent.get();
        sName = sName + ".";
        sName = sName + d_elementName.get();
        sharedTouch.reset(new vrb::SharedCallback(sName + "_touch"));
        sharedTouch->setUpdateFunction([this]() {
            if (d_shared.get())
            {
                double timeStamp = System::the->time();
                d_touchTime.set(timeStamp);
                eventOut(timeStamp, "touchTime", d_touchTime);
            }
        });
        sharedRelease.reset(new vrb::SharedCallback(sName + "_release"));
        sharedRelease->setUpdateFunction([this]() {
            if (d_shared.get())
            {
                double timeStamp = System::the->time();
                d_releaseTime.set(timeStamp);
                eventOut(timeStamp, "releaseTime", d_releaseTime);
            }
        });
    }
    // the elements are created in subclasses
}

//
//
//
// TOGGLE_BUTTON
//
//
//

void VrmlNodeTUIToggleButton::initFields(VrmlNodeTUIToggleButton *node, vrml::VrmlNodeType *t)
{
    VrmlNodeTUIElement::initFields(node, t);

    auto updateFunc = [](VrmlNodeTUIToggleButton *node,bool state){
            if(node->d_TUIElement != NULL)
            {
                node->d_choice.set(state ? 0 : -1);
                node->d_state.set(state);
                vvTUIToggleButton *tb = (vvTUIToggleButton *)node->d_TUIElement;
                tb->setState(node->d_state.get());
                if (node->sharedState && node->d_shared.get())
				    *node->sharedState = state;
            }
        };

    initFieldsHelper(node, t, 
        exposedField("choice", &VrmlNodeTUIToggleButton::d_choice, [updateFunc, node](auto f){
            updateFunc(node, node->d_choice.get() >= 0);
        }),
        exposedField("state", &VrmlNodeTUIToggleButton::d_state, [updateFunc, node](auto f){
            updateFunc(node, node->d_state.get());
        }));
}

const char *VrmlNodeTUIToggleButton::typeName() 
{
    return "TUIToggleButton";
}

void VrmlNodeTUIToggleButton::eventIn(double timeStamp,
	const char* eventName,
	const VrmlField* fieldValue)
{
	setModified();
	VrmlNodeTUIElement::eventIn(timeStamp, eventName, fieldValue);
	if (d_TUIElement != NULL)
	{
		if (strcmp(eventName, "elementName") == 0)
		{
		}
	}
}

VrmlNodeTUIToggleButton::VrmlNodeTUIToggleButton(VrmlScene *scene)
    : VrmlNodeTUIElement(scene, typeName())
    , d_state(false)
    , d_choice(-1)
{
}

VrmlNodeTUIToggleButton::VrmlNodeTUIToggleButton(const VrmlNodeTUIToggleButton& n)
: VrmlNodeTUIElement(n), d_state(n.d_state), d_choice(n.d_choice)
{
}

void VrmlNodeTUIToggleButton::sendStateToVrml(bool state)
{
    d_state.set(state);
    d_choice.set(state ? 0 : -1);

    double timeStamp = System::the->time();
    eventOut(timeStamp, "state", d_state);
    eventOut(timeStamp, "choice", d_choice);    
}


void VrmlNodeTUIToggleButton::tabletEvent(vvTUIElement *)
{
    vvTUIToggleButton *tb = (vvTUIToggleButton *)d_TUIElement;
	
	if (sharedState)
        *sharedState = tb->getState();
    
    sendStateToVrml(tb->getState());
}

void VrmlNodeTUIToggleButton::render(Viewer *viewer)
{
    if (isModified())
    {
        if (d_TUIElement == NULL)
        {
            d_TUIElement = (vvTUIElement *)new vvTUIToggleButton(d_elementName.get(), getID(d_parent.get()));
            d_TUIElement->setEventListener(this);
            VrmlTUIElements.push_back(d_TUIElement);
            d_TUIElement->setPos((int)d_pos.x(), (int)d_pos.y());
            if (strcmp(d_elementName.get(), "") != 0 && strcmp(d_parent.get(), "") != 0 && sharedState == nullptr)
            {
                std::string sName = d_parent.get();
                sName = sName + ".";
                sName = sName + d_elementName.get();
                sharedState.reset(new vrb::SharedState<bool>(sName, d_state.get()));
                sharedState->setUpdateFunction([this]() {
                    if (d_shared.get())
                    {
                        vvTUIToggleButton* tb = (vvTUIToggleButton*)d_TUIElement;
                        tb->setState(*sharedState);
                        sendStateToVrml(tb->getState());
                    }
                    });
            }
        }
        VrmlNodeTUIElement::render(viewer);
        vvTUIToggleButton *tb = (vvTUIToggleButton *)d_TUIElement;
        tb->setState(d_state.get());
        sendStateToVrml(tb->getState());
        clearModified();
    }
    // the elements are created in subclasses
}

//
//
//
// FRAME
//
//
//



void VrmlNodeTUIFrame::initFields(VrmlNodeTUIFrame *node, vrml::VrmlNodeType *t)
{
    VrmlNodeTUIElement::initFields(node, t);
    initFieldsHelper(node, t, 
        exposedField("shape", &VrmlNodeTUIFrame::d_shape),
        exposedField("style", &VrmlNodeTUIFrame::d_style));
}

const char *VrmlNodeTUIFrame::typeName() 
{
    return "TUIFrame";
}

VrmlNodeTUIFrame::VrmlNodeTUIFrame(VrmlScene *scene)
    : VrmlNodeTUIElement(scene, typeName())
    , d_shape(0)
    , d_style(0)
{
}
VrmlNodeTUIFrame::VrmlNodeTUIFrame(const VrmlNodeTUIFrame& n)
    : VrmlNodeTUIElement(n)
    , d_shape(n.d_shape)
    , d_style(n.d_style)
{
}

VrmlNodeTUIFrame::~VrmlNodeTUIFrame()
{
    VrmlTUIFrames.remove(static_cast<vvTUIFrame *>(d_TUIElement));
}

void VrmlNodeTUIFrame::render(Viewer *viewer)
{
    if (isModified())
    {
        list<vvTUIFrame *>::iterator tuiListIter;
        int found = -1;
        for (tuiListIter = VrmlTUIFrames.begin(); tuiListIter != VrmlTUIFrames.end(); tuiListIter++)
            if ((found = strcmp((*tuiListIter)->getName().c_str(), d_elementName.get())) >= 0)
                break;

        if (found != 0)
        {
            if (d_TUIElement == NULL)
            {
                vvTUIFrame *coFrame = new vvTUIFrame(d_elementName.get(), getID(d_parent.get()));
                coFrame->setShape(d_shape.get());
                coFrame->setStyle(d_style.get());
                if ((found > 0) || (tuiListIter == VrmlTUIFrames.end()))
                    VrmlTUIFrames.insert(tuiListIter, coFrame);
                else
                    VrmlTUIFrames.insert(++tuiListIter, coFrame);
                d_TUIElement = (vvTUIElement *)coFrame;
                VrmlTUIElements.push_back(d_TUIElement);
                d_TUIElement->setPos((int)d_pos.x(), (int)d_pos.y());
            }
            VrmlNodeTUIElement::render(viewer);
        }
        clearModified();
    }
    // the elements are created in subclasses
}

//
//
//
// Splitter
//
//
//

void VrmlNodeTUISplitter::initFields(VrmlNodeTUISplitter *node, vrml::VrmlNodeType *t)
{
    VrmlNodeTUIElement::initFields(node, t);
    initFieldsHelper(node, t, 
        exposedField("shape", &VrmlNodeTUISplitter::d_shape),
        exposedField("style", &VrmlNodeTUISplitter::d_style),
        exposedField("orientation", &VrmlNodeTUISplitter::d_orientation));
}

const char *VrmlNodeTUISplitter::typeName() 
{
    return "TUISplitter";
}   

VrmlNodeTUISplitter::VrmlNodeTUISplitter(VrmlScene *scene)
    : VrmlNodeTUIElement(scene, typeName())
    , d_shape(0)
    , d_style(0)
    , d_orientation(0x1)
{
}
VrmlNodeTUISplitter::VrmlNodeTUISplitter(const VrmlNodeTUISplitter& n)
    : VrmlNodeTUIElement(n)
    , d_shape(n.d_shape)
    , d_style(n.d_style)
    , d_orientation(n.d_orientation)
{
}

void VrmlNodeTUISplitter::render(Viewer *viewer)
{
    if (isModified())
    {
        if (d_TUIElement == NULL)
        {
            vvTUISplitter *coSplit = new vvTUISplitter(d_elementName.get(), getID(d_parent.get()));
            coSplit->setShape(d_shape.get());
            coSplit->setStyle(d_style.get());
            coSplit->setOrientation(d_orientation.get());
            d_TUIElement = (vvTUIElement *)coSplit;
            VrmlTUIElements.push_back(d_TUIElement);
            d_TUIElement->setPos((int)d_pos.x(), (int)d_pos.y());
        }
        VrmlNodeTUIElement::render(viewer);
        clearModified();
    }
    // the elements are created in subclasses
}

//
//
//
// LABEL
//
//
//


void VrmlNodeTUILabel::initFields(VrmlNodeTUILabel *node, vrml::VrmlNodeType *t)
{
    VrmlNodeTUIElement::initFields(node, t);
}

const char *VrmlNodeTUILabel::typeName() 
{
    return "TUILabel";
}

VrmlNodeTUILabel::VrmlNodeTUILabel(VrmlScene *scene)
    : VrmlNodeTUIElement(scene, typeName())
{
}
VrmlNodeTUILabel::VrmlNodeTUILabel(const VrmlNodeTUILabel& n)
    : VrmlNodeTUIElement(n)
{
}

void VrmlNodeTUILabel::render(Viewer *viewer)
{
    if (isModified())
    {
        if (d_TUIElement == NULL)
        {
            d_TUIElement = (vvTUIElement *)new vvTUILabel(d_elementName.get(), getID(d_parent.get()));
            VrmlTUIElements.push_back(d_TUIElement);
            d_TUIElement->setPos((int)d_pos.x(), (int)d_pos.y());
        }
        VrmlNodeTUIElement::render(viewer);
        clearModified();
    }
    // the elements are created in subclasses
}

//
//
//
// FloatSlider
//
//
//

void VrmlNodeTUIFloatSlider::initFields(VrmlNodeTUIFloatSlider *node, vrml::VrmlNodeType *t)
{
    VrmlNodeTUIElement::initFields(node, t);
    initFieldsHelper(node, t, 
        exposedField("min", &VrmlNodeTUIFloatSlider::d_min, [node](auto f){
            vvTUISlider *ts = dynamic_cast<vvTUISlider *>(node->d_TUIElement);
            if(ts)
                ts->setMin(node->d_min.get());
        }),
        exposedField("max", &VrmlNodeTUIFloatSlider::d_max, [node](auto f){
            vvTUISlider *ts = dynamic_cast<vvTUISlider *>(node->d_TUIElement);
            if(ts)
                ts->setMax(node->d_max.get());
        }),
        exposedField("value", &VrmlNodeTUIFloatSlider::d_value, [node](auto f){
            vvTUISlider *ts = dynamic_cast<vvTUISlider *>(node->d_TUIElement);
            if(ts)
            {
                ts->setValue(node->d_value.get());
                if(node->sharedState)
                    *node->sharedState = node->d_value.get();
            }
        }),
        exposedField("orientation", &VrmlNodeTUIFloatSlider::d_orientation, [node](auto f){
            vvTUISlider *ts = dynamic_cast<vvTUISlider *>(node->d_TUIElement);
            if(ts)
            {
                bool ori = false;
                if (strcasecmp(node->d_orientation.get(), "horizontal") == 0)
                    ori = true;
                ts->setOrientation(ori);
            }
        }));
}

const char *VrmlNodeTUIFloatSlider::typeName() 
{
    return "TUIFloatSlider";
}

VrmlNodeTUIFloatSlider::VrmlNodeTUIFloatSlider(VrmlScene *scene)
    : VrmlNodeTUIElement(scene, typeName())
    , d_min(0.0)
    , d_max(0.0)
    , d_value(50.0)
    , d_orientation("horizontal")
{
}

VrmlNodeTUIFloatSlider::VrmlNodeTUIFloatSlider(const VrmlNodeTUIFloatSlider& n)
    : VrmlNodeTUIElement(n)
    , d_min(n.d_min)
    , d_max(n.d_max)
    , d_value(n.d_value)
    , d_orientation(n.d_orientation)
{
}

void VrmlNodeTUIFloatSlider::tabletEvent(vvTUIElement *)
{
    double timeStamp = System::the->time();
    vvTUIFloatSlider *sl = (vvTUIFloatSlider *)d_TUIElement;
    d_value.set(sl->getValue());
	if (sharedState)
	{
		*sharedState = sl->getValue();
	}
    eventOut(timeStamp, "value", d_value);
    
}

void VrmlNodeTUIFloatSlider::render(Viewer *viewer)
{
    if (isModified())
    {
        vvTUIFloatSlider *fs;
        if (d_TUIElement == NULL)
        {
            fs = new vvTUIFloatSlider(d_elementName.get(), getID(d_parent.get()));
            d_TUIElement = (vvTUIElement *)fs;

            d_TUIElement->setEventListener(this);
            VrmlTUIElements.push_back(d_TUIElement);
            fs = (vvTUIFloatSlider *)d_TUIElement;
            fs->setMin(d_min.get());
            fs->setMax(d_max.get());
            fs->setValue(d_value.get());
	    //fprintf(stderr,"%s: min %f max %f value %f\n",d_elementName.get(),d_min.get(),d_max.get(),d_value.get());

            bool ori = false;
            if (strcasecmp(d_orientation.get(), "horizontal") == 0)
                ori = true;
            fs->setOrientation(ori);
            d_TUIElement->setPos((int)d_pos.x(), (int)d_pos.y());
			if (strcmp(d_elementName.get(), "") != 0 && strcmp(d_parent.get(), "") != 0 && sharedState == nullptr)
			{
				std::string sName = d_parent.get();
				sName = sName + ".";
				sName = sName + d_elementName.get();
				sharedState.reset(new vrb::SharedState<float>(sName, d_value.get()));
				sharedState->setUpdateFunction([this]() {
					if (d_shared.get())
					{
						vvTUIFloatSlider* sl = (vvTUIFloatSlider*)d_TUIElement;
						double timeStamp = System::the->time();
						sl->setValue(*sharedState);
						d_value.set(sl->getValue());
						eventOut(timeStamp, "value", d_value);
					}
					});
			}
        }
        VrmlNodeTUIElement::render(viewer);
        clearModified();
    }
    // the elements are created in subclasses
}



void VrmlNodeTUIFloatSlider::eventIn(double timeStamp,
                                 const char *fieldName,
                                 const VrmlField *fieldValue)
{
    setModified();
    VrmlNodeTUIElement::eventIn(timeStamp, fieldName, fieldValue);     
    vvTUIFloatSlider *ts = dynamic_cast<vvTUIFloatSlider *>(d_TUIElement);
    if(ts!=NULL)
    {
        if(strcmp(fieldName,"min")==0)
        {
            ts->setMin(d_min.get());
        }
        else if(strcmp(fieldName,"max")==0)
        {
            ts->setMax(d_max.get());
        }
        else if(strcmp(fieldName,"value")==0)
        {
            ts->setValue(d_value.get());
			if (sharedState)
			{
				*sharedState = d_value.get();
			}
	    
        }
        else if(strcmp(fieldName,"orientation")==0)
        {
            bool ori = false;
            if (strcasecmp(d_orientation.get(), "horizontal") == 0)
                ori = true;
            ts->setOrientation(ori);
        }
    }
}

//
//
//
// Slider
//
//
//

void VrmlNodeTUISlider::initFields(VrmlNodeTUISlider *node, vrml::VrmlNodeType *t)
{
    VrmlNodeTUIElement::initFields(node, t);
    initFieldsHelper(node, t, 
        exposedField("min", &VrmlNodeTUISlider::d_min, [node](auto f){
            vvTUISlider *ts = dynamic_cast<vvTUISlider *>(node->d_TUIElement);
            if(ts)
                ts->setMin(node->d_min.get());
        }),
        exposedField("max", &VrmlNodeTUISlider::d_max, [node](auto f){
            vvTUISlider *ts = dynamic_cast<vvTUISlider *>(node->d_TUIElement);
            if(ts)
                ts->setMax(node->d_max.get());
        }),
        exposedField("value", &VrmlNodeTUISlider::d_value, [node](auto f){
            vvTUISlider *ts = dynamic_cast<vvTUISlider *>(node->d_TUIElement);
            if(ts)
                ts->setValue(node->d_value.get());
        }),
        exposedField("orientation", &VrmlNodeTUISlider::d_orientation, [node](auto f){
            vvTUISlider *ts = dynamic_cast<vvTUISlider *>(node->d_TUIElement);
            if(ts)
            {
                bool ori = false;
                if (strcasecmp(node->d_orientation.get(), "horizontal") == 0)
                    ori = true;
                ts->setOrientation(ori);
            }
        }));
}

const char *VrmlNodeTUISlider::typeName() 
{
    return "TUISlider";
}

VrmlNodeTUISlider::VrmlNodeTUISlider(VrmlScene *scene)
    : VrmlNodeTUIElement(scene, typeName())
    , d_min(0)
    , d_max(0)
    , d_value(50)
    , d_orientation("horizontal")
{
}
VrmlNodeTUISlider::VrmlNodeTUISlider(const VrmlNodeTUISlider& n)
    : VrmlNodeTUIElement(n)
    , d_min(n.d_min)
    , d_max(n.d_min)
    , d_value(n.d_value)
    , d_orientation(n.d_orientation)
{
}

void VrmlNodeTUISlider::tabletEvent(vvTUIElement *)
{
    double timeStamp = System::the->time();
    vvTUISlider *sl = (vvTUISlider *)d_TUIElement;
    d_value.set(sl->getValue());
    eventOut(timeStamp, "value", d_value);
    
}

void VrmlNodeTUISlider::render(Viewer *viewer)
{
    if (isModified())
    {
        if (d_TUIElement == NULL)
        {
            d_TUIElement = (vvTUIElement *)new vvTUISlider(d_elementName.get(), getID(d_parent.get()));
            d_TUIElement->setEventListener(this);
            VrmlTUIElements.push_back(d_TUIElement);
            vvTUISlider *ts = (vvTUISlider *)d_TUIElement;
            ts->setMin(d_min.get());
            ts->setMax(d_max.get());
            ts->setValue(d_value.get());
            d_TUIElement->setPos((int)d_pos.x(), (int)d_pos.y());
            bool ori = false;
            if (strcasecmp(d_orientation.get(), "horizontal") == 0)
                ori = true;
            ts->setOrientation(ori);
        }

        VrmlNodeTUIElement::render(viewer);
        clearModified();
    }
    // the elements are created in subclasses
}

void VrmlNodeTUISlider::eventIn(double timeStamp,
                                 const char *fieldName,
                                 const VrmlField *fieldValue)
{
    setModified();
    VrmlNodeTUIElement::eventIn(timeStamp, fieldName, fieldValue);     
    vvTUISlider *ts = dynamic_cast<vvTUISlider *>(d_TUIElement);
    if(ts!=NULL)
    {
        if(strcmp(fieldName,"min")==0)
        {
            ts->setMin(d_min.get());
        }
        else if(strcmp(fieldName,"max")==0)
        {
            ts->setMax(d_max.get());
        }
        else if(strcmp(fieldName,"value")==0)
        {
            ts->setValue(d_value.get());
        }
        else if(strcmp(fieldName,"orientation")==0)
        {
            bool ori = false;
            if (strcasecmp(d_orientation.get(), "horizontal") == 0)
                ori = true;
            ts->setOrientation(ori);
        }
        
    }
}

//
//
//
// ComboBox
//
//
//

void VrmlNodeTUIComboBox::initFields(VrmlNodeTUIComboBox *node, vrml::VrmlNodeType *t)
{
    VrmlNodeTUIElement::initFields(node, t);
    initFieldsHelper(node, t, 
        exposedField("items", &VrmlNodeTUIComboBox::d_items),
        exposedField("withNone", &VrmlNodeTUIComboBox::d_withNone),
        exposedField("defaultChoice", &VrmlNodeTUIComboBox::d_defaultChoice),
        exposedField("choice", &VrmlNodeTUIComboBox::d_choice, [node](auto f){
            vvTUIComboBox *cb = dynamic_cast<vvTUIComboBox *>(node->d_TUIElement);
            if(cb)
            {
                if (node->sharedState)
                {
                    *node->sharedState = node->d_choice.get();
                }
                if (node->d_withNone.get())
                    cb->setSelectedEntry(node->d_choice.get() + 1);
                else
                    cb->setSelectedEntry(node->d_choice.get());
            }
        }));
}

const char *VrmlNodeTUIComboBox::typeName() 
{
    return "TUIComboBox";
}

VrmlNodeTUIComboBox::VrmlNodeTUIComboBox(VrmlScene *scene)
    : VrmlNodeTUIElement(scene, typeName())
    , d_withNone(true)
    , d_defaultChoice(0)
{
}
VrmlNodeTUIComboBox::VrmlNodeTUIComboBox(const VrmlNodeTUIComboBox& n)
    : VrmlNodeTUIElement(n)
    , d_withNone(n.d_withNone)
    , d_defaultChoice(n.d_defaultChoice)
{
}

void VrmlNodeTUIComboBox::tabletEvent(vvTUIElement *)
{
    double timeStamp = System::the->time();
    vvTUIComboBox *cb = (vvTUIComboBox *)d_TUIElement;
    if (d_withNone.get())
        d_choice.set(cb->getSelectedEntry() - 1);
    else
        d_choice.set(cb->getSelectedEntry());
    eventOut(timeStamp, "choice", d_choice);
	if (sharedState)
	{
		*sharedState = d_choice.get();
	}
}

void VrmlNodeTUIComboBox::render(Viewer *viewer)
{
    if (isModified())
    {
        if (d_TUIElement == NULL)
        {
            vvTUIComboBox *cb = new vvTUIComboBox(d_elementName.get(), getID(d_parent.get()));
            int i;
            for (i = 0; i < d_items.size(); i++)
                cb->addEntry(d_items.get(i));
            if (d_withNone.get())
                cb->setSelectedEntry(d_defaultChoice.get() + 1);
            else
                cb->setSelectedEntry(d_defaultChoice.get());
            d_TUIElement = (vvTUIElement *)cb;
            d_TUIElement->setEventListener(this);
            VrmlTUIElements.push_back(d_TUIElement);
            d_TUIElement->setPos((int)d_pos.x(), (int)d_pos.y());

			if (strcmp(d_elementName.get(), "") != 0 && strcmp(d_parent.get(), "") != 0 && sharedState == nullptr)
			{
				std::string sName = d_parent.get();
				sName = sName + ".";
				sName = sName + d_elementName.get();
				sharedState.reset(new vrb::SharedState<int>(sName, d_choice.get()));
				sharedState->setUpdateFunction([this]() {
					if (d_shared.get())
					{
						vvTUIComboBox* cb = (vvTUIComboBox*)d_TUIElement;
						double timeStamp = System::the->time();
						cb->setSelectedEntry(*sharedState);
						d_choice.set(*sharedState);
						eventOut(timeStamp, "choice", d_choice);
					}
					});
			}
        }
        VrmlNodeTUIElement::render(viewer);
        clearModified();
    }
    // the elements are created in subclasses
}

//
//
//
// ListBox
//
//
//

void VrmlNodeTUIListBox::initFields(VrmlNodeTUIListBox *node, vrml::VrmlNodeType *t)
{
    VrmlNodeTUIElement::initFields(node, t);
    initFieldsHelper(node, t, 
        exposedField("items", &VrmlNodeTUIListBox::d_items),
        exposedField("withNone", &VrmlNodeTUIListBox::d_withNone),
        exposedField("defaultChoice", &VrmlNodeTUIListBox::d_defaultChoice));

    if(t)
        t->addEventOut("choice", VrmlField::SFINT32);     
}

const char *VrmlNodeTUIListBox::typeName() 
{
    return "TUIListBox";
}

VrmlNodeTUIListBox::VrmlNodeTUIListBox(VrmlScene *scene)
    : VrmlNodeTUIElement(scene, typeName())
    , d_withNone(true)
    , d_defaultChoice(0)
{
}
VrmlNodeTUIListBox::VrmlNodeTUIListBox(const VrmlNodeTUIListBox& n)
    : VrmlNodeTUIElement(n)
    , d_withNone(n.d_withNone)
    , d_defaultChoice(n.d_defaultChoice)
{
}

void VrmlNodeTUIListBox::tabletEvent(vvTUIElement *)
{
    double timeStamp = System::the->time();
    vvTUIListBox *cb = (vvTUIListBox *)d_TUIElement;
    if (d_withNone.get())
        d_choice.set(cb->getSelectedEntry() - 1);
    else
        d_choice.set(cb->getSelectedEntry());
    eventOut(timeStamp, "choice", d_choice);
	if (sharedState)
	{
		*sharedState = d_choice.get();
	}
}

void VrmlNodeTUIListBox::render(Viewer *viewer)
{
    if (isModified())
    {
        if (d_TUIElement == NULL)
        {
            vvTUIListBox *cb = new vvTUIListBox(d_elementName.get(), getID(d_parent.get()));
            int i;
            for (i = 0; i < d_items.size(); i++)
                cb->addEntry(d_items.get(i));
            if (d_withNone.get())
                cb->setSelectedEntry(d_defaultChoice.get() + 1);
            else
                cb->setSelectedEntry(d_defaultChoice.get());
            d_TUIElement = (vvTUIElement *)cb;
            d_TUIElement->setEventListener(this);
            VrmlTUIElements.push_back(d_TUIElement);
            d_TUIElement->setPos((int)d_pos.x(), (int)d_pos.y());
			if (strcmp(d_elementName.get(), "") != 0 && strcmp(d_parent.get(), "") != 0 && sharedState == nullptr)
			{
				std::string sName = d_parent.get();
				sName = sName + ".";
				sName = sName + d_elementName.get();
				sharedState.reset(new vrb::SharedState<int>(sName, d_choice.get()));
				sharedState->setUpdateFunction([this]() {
					if (d_shared.get())
					{
						vvTUIListBox* cb = (vvTUIListBox*)d_TUIElement;
						double timeStamp = System::the->time();
						cb->setSelectedEntry(*sharedState);
						d_choice.set(*sharedState);
						eventOut(timeStamp, "choice", d_choice);
					}
					});
			}
        }
        VrmlNodeTUIElement::render(viewer);
        clearModified();
    }
    // the elements are created in subclasses
}

//
//
//
// Map
//
//
//

void VrmlNodeTUIMap::initFields(VrmlNodeTUIMap *node, vrml::VrmlNodeType *t)
{
    VrmlNodeTUIElement::initFields(node, t);
    initFieldsHelper(node, t, 
        exposedField("ox", &VrmlNodeTUIMap::d_ox),
        exposedField("oy", &VrmlNodeTUIMap::d_oy),
        exposedField("xSize", &VrmlNodeTUIMap::d_xSize),
        exposedField("ySize", &VrmlNodeTUIMap::d_ySize),
        exposedField("height", &VrmlNodeTUIMap::d_height),
        exposedField("maps", &VrmlNodeTUIMap::d_maps));

    if(t)
    {
        t->addEventOut("currentMap", VrmlField::SFINT32);
        t->addEventOut("currentPos", VrmlField::SFVEC3F);
        t->addEventOut("currentRot", VrmlField::SFROTATION);
    }        

}

const char *VrmlNodeTUIMap::typeName() 
{
    return "TUIMap";
}

VrmlNodeTUIMap::VrmlNodeTUIMap(VrmlScene *scene)
    : VrmlNodeTUIElement(scene, typeName())
    , d_currentMap(-1)
    , d_currentPos(0, 0, 0)
{
}

VrmlNodeTUIMap::VrmlNodeTUIMap(const VrmlNodeTUIMap& n)
    : VrmlNodeTUIElement(n)
    , d_currentMap(n.d_currentMap)
    , d_currentPos(n.d_currentPos)
{
}

void VrmlNodeTUIMap::tabletEvent(vvTUIElement *)
{
    double timeStamp = System::the->time();
    vvTUIMap *cb = (vvTUIMap *)d_TUIElement;
    d_currentMap.set(cb->mapNum);
    d_currentPos.set(cb->xPos, cb->yPos, cb->height);
    d_currentRot.set(0, 1, 0, cb->angle);
    eventOut(timeStamp, "currentMap", d_currentMap);
    eventOut(timeStamp, "currentPos", d_currentPos);
    eventOut(timeStamp, "currentRot", d_currentRot);
}

void VrmlNodeTUIMap::render(Viewer *viewer)
{
    if (isModified())
    {
        if (d_TUIElement == NULL)
        {
            vvTUIMap *cb = new vvTUIMap(d_elementName.get(), getID(d_parent.get()));
            int i;
            for (i = 0; i < d_maps.size(); i++)
                cb->addMap(d_maps.get(i), d_ox[i], d_oy[i], d_xSize[i], d_ySize[i], d_height[i]);
            d_TUIElement = (vvTUIElement *)cb;
            d_TUIElement->setEventListener(this);
            VrmlTUIElements.push_back(d_TUIElement);
            d_TUIElement->setPos((int)d_pos.x(), (int)d_pos.y());
        }
        VrmlNodeTUIElement::render(viewer);
        clearModified();
    }
    // the elements are created in subclasses
}
