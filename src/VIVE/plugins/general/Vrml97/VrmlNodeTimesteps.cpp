/* This file is part of COVISE.

   You can use it under the terms of the GNU Lesser General Public License
   version 2.1 or later, see lgpl-2.1.txt.

 * License: LGPL 2+ */

//
//  Vrml 97 library
//  Copyright (C) 2001 Uwe Woessner
//
//  %W% %G%
//  VrmlNodeTimesteps.cpp
#ifdef _WIN32
#if (_MSC_VER >= 1300) && !(defined(MIDL_PASS) || defined(RC_INVOKED))
#define POINTER_64 __ptr64
#else
#define POINTER_64
#endif
#include <winsock2.h>
#include <windows.h>
#endif
#include <util/common.h>
#include <vrml97/vrml/config.h>
#include <vrml97/vrml/VrmlNodeType.h>
#include <vrml97/vrml/coEventQueue.h>

#include <vrml97/vrml/MathUtils.h>
#include <vrml97/vrml/System.h>
#include <vrml97/vrml/Viewer.h>
#include <vrml97/vrml/VrmlScene.h>
#include <core/vvAnimationManager.h>
#include <math.h>

#include <util/byteswap.h>

#include "VrmlNodeTimesteps.h"
#include <algorithm>

static list<VrmlNodeTimesteps *> allTimesteps;

void VrmlNodeTimesteps::update()
{
    if (allTimesteps.empty()) return;
    static int previousFrame = -1;
    int frame = vvAnimationManager::instance()->getAnimationFrame();
    if (frame == previousFrame) return;
    previousFrame = frame;
    for (auto *node : allTimesteps) node->setModified();
}

void VrmlNodeTimesteps::initFields(VrmlNodeTimesteps *node, VrmlNodeType *t)
{
    VrmlNodeChild::initFields(node, t); // Parent class
    initFieldsHelper(node, t, 
                     exposedField("numTimesteps", &VrmlNodeTimesteps::d_numTimesteps, [node](auto f){
                            vvAnimationManager::instance()->setNumTimesteps(node->d_numTimesteps.get(), node);
                     }),
                     exposedField("enabled", &VrmlNodeTimesteps::d_enabled, [](auto f){
                            vvAnimationManager::instance()->enableAnimation(f->get());
                     }),
                     exposedField("timestep", &VrmlNodeTimesteps::d_currentTimestep, [](auto f){
                            vvAnimationManager::instance()->requestAnimationFrame(f->get());
                     }),
                     exposedField("loop", &VrmlNodeTimesteps::d_loop),
                     exposedField("speed", &VrmlNodeTimesteps::d_maxFrameRate, [](auto f){ vvAnimationManager::instance()->setAnimationSpeed(f->get());
                     }));
    
    if(t)
    {
        t->addEventOut("fraction_changed", VrmlField::SFFLOAT);
    }                     

}

const char *VrmlNodeTimesteps::typeName() 
{
    return "Timesteps";
}

VrmlNodeTimesteps::VrmlNodeTimesteps(VrmlScene *scene)
    : VrmlNodeChild(scene, typeName())
    , d_numTimesteps(0)
    , d_fraction_changed(0.0)
    , d_enabled(true)
    , d_loop(true)
    , d_maxFrameRate(0)
{
    vvAnimationManager::instance()->showAnimMenu(true);
    setModified();
}

void VrmlNodeTimesteps::addToScene(VrmlScene *s, const char *relUrl)
{
    (void)relUrl;
    bool registered = std::find(allTimesteps.begin(), allTimesteps.end(), this) != allTimesteps.end();
    if (d_scene == s && registered) return;
    allTimesteps.remove(this);
    if (registered) vvAnimationManager::instance()->removeTimestepProvider(this);
    d_scene = s;
    if (s)
    {
        allTimesteps.push_front(this);
        vvAnimationManager::instance()->setNumTimesteps(d_numTimesteps.get(), this);
    }
}

// need copy constructor for new markerName (each instance definitely needs a new marker Name) ...

VrmlNodeTimesteps::VrmlNodeTimesteps(const VrmlNodeTimesteps &n)
    : VrmlNodeChild(n)
    , d_numTimesteps(n.d_numTimesteps)
    , d_currentTimestep(n.d_currentTimestep)
    , d_fraction_changed(n.d_fraction_changed)
    , d_enabled(n.d_enabled)
    , d_loop(n.d_loop)
    , d_maxFrameRate(n.d_maxFrameRate)
{
    vvAnimationManager::instance()->showAnimMenu(true);
    setModified();
}

VrmlNodeTimesteps::~VrmlNodeTimesteps()
{
    bool registered = std::find(allTimesteps.begin(), allTimesteps.end(), this) != allTimesteps.end();
    allTimesteps.remove(this);
    if (registered) vvAnimationManager::instance()->removeTimestepProvider(this);
}

VrmlNodeTimesteps *VrmlNodeTimesteps::toTimesteps() const
{
    return (VrmlNodeTimesteps *)this;
}

void VrmlNodeTimesteps::render(Viewer *viewer)
{
    (void)viewer;
    double timeNow = System::the->time();
    int numTimeSteps = d_numTimesteps.get();

    float fraction = 0;
    if(numTimeSteps<=0)
    {
        numTimeSteps = vvAnimationManager::instance()->getNumTimesteps();
    }
    if (numTimeSteps > 0)
    {
        fraction = float(vvAnimationManager::instance()->getAnimationFrame() % numTimeSteps) / (float)numTimeSteps;
    }
    if (d_fraction_changed.get() != fraction)
    {
        d_fraction_changed.set(fraction);
        eventOut(timeNow, "fraction_changed", d_fraction_changed);
    }
    if (d_numTimesteps.get() <=0 && d_numTimesteps.get() != vvAnimationManager::instance()->getNumTimesteps())
    {
        d_numTimesteps.set(vvAnimationManager::instance()->getNumTimesteps());
        eventOut(timeNow, "numTimesteps", d_numTimesteps);
    }
    if(d_currentTimestep.get() != vvAnimationManager::instance()->getAnimationFrame())
    {
        d_currentTimestep.set(vvAnimationManager::instance()->getAnimationFrame());
        eventOut(timeNow, "timestep_changed", d_currentTimestep);
    }
    clearModified();
}
