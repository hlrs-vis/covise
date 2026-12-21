/* This file is part of COVISE.

   You can use it under the terms of the GNU Lesser General Public License
   version 2.1 or later, see lgpl-2.1.txt.

 * License: LGPL 2+ */

/************************************************************************
 *                                                                      *
 *                                                                      *
 *                            (C) 1996-200                              *
 *              Computer Centre University of Stuttgart                 *
 *                         Allmandring 30                               *
 *                       D-70550 Stuttgart                              *
 *                            Germany                                   *
 *									*
 *									*
 *	File            vvLighting.cpp                                *
 *									*
 *	Description     scene graph class                               *
 *                                                                      *
 *	Author          D. Rainer				        *
 *                 F. Foehl                                             *
 *                 U. Woessner                                          *
 *                                                                      *
 *	Date            20.08.97                                        *
 *                 10.07.98 Performer C++ Interface                     *
 *                 20.11.00 Pinboard config through covise.config       *
 ************************************************************************/

#include <config/CoviseConfig.h>

#include "vvLighting.h"
#include "vvSceneGraph.h"
#include "vvPluginSupport.h"
//#include "coVRShadowManager.h"
#include <vsg/nodes/Group.h>
#include <vsg/maths/mat4.h>
#include <vsg/nodes/MatrixTransform.h>
#include <vsg/lighting/PointLight.h> 
#include <vsg/lighting/DirectionalLight.h>
#include <vsg/lighting/SpotLight.h> 
#include <algorithm>
#include <iostream>

#include <ui/Button.h>
#include <ui/Menu.h>
#include <ui/SelectionList.h>
#include <ui/Slider.h>

using namespace vsg;
using namespace vive;
using covise::coCoviseConfig;

static void setSpecularLight(vsg::Light *l, const vsg::vec4 &c, float f)
{
    PointLight* pl= dynamic_cast<vsg::PointLight*>(l);
    //if (pl)
     //   pl->setSpecular(vsg::vec4(std::min(c[0]*f,1.f), std::min(c[1]*f,1.f), std::min(c[2]*f,1.f), 1.));
}

vvLighting *vvLighting::s_instance = NULL;

vvLighting *vvLighting::instance()
{
    if (!s_instance)
        s_instance = new vvLighting;
    return s_instance;
}

vvLighting::vvLighting()
    : lightingMenu_(NULL)
    , switchHeadlight_(NULL)
    , headlightState(true)
    , switchOtherlights_(NULL)
    , otherlightsState(false)
    , strengthSpecularlight_(NULL)
    , specularlightStrength(0.f)
    , switchSpotlight_(NULL)
    , spotlightState(false)
{
    config();
    init();
}

void vvLighting::init()
{
    if (vv->debugLevel(2))
        fprintf(stderr, "\nnew vvLighting\n");

    config();

    // ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    //  Create sun  (overhead light)
    initSunLight();

    // ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    //  Create Lamp  (hand light)
    initLampLight();

    // ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    //  Create Menu Light
    //initMenuLight();

    // ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    //  Create other lights  (overhead light)
    initOtherLight();
}

vvLighting::~vvLighting()
{
    if (vv->debugLevel(2))
        fprintf(stderr, "\ndelete vvLighting\n");

    s_instance = NULL;
}

void vvLighting::config()
{
    if (vv->debugLevel(3))
        fprintf(stderr, "vvLighting::readConfigFile\n");

    spotlightState = coCoviseConfig::isOn("VIVE.Spotlight", spotlightState);
    specularlightStrength = coCoviseConfig::isOn("VIVE.Specular", specularlightStrength>0.) ? 1.f : 0.f;
}

void vvLighting::initSunLight()
{
    static const LightDef headlightDefault = {
        { // diffuse
          1.0, 1.0, 1.0
        },
        { // specular
          1.0, 1.0, 1.0
        },
        { // ambient
          0.3f, 0.3f, 0.3f
        },
        { // position
          0.0, -10000.0, 10000.0, 0.0
        },
        { // Spot: x,y,z,expo,angle
          0.0, 0.0, -1.0, 0.0, 180.0
        }
    };
    headlight = createLightSource("Sun", headlightDefault, true);
    if (headlight)
    {
        // save values in case we switch off specular
        //headlightSpec = ((osg::Light *)headlight->getLight())->getSpecular();
        const auto f = specularlightStrength;
        //setSpecularLight(headlight->getLight(), headlightSpec, f);

        addLight(headlight);
        headlightState = coCoviseConfig::isOn("VIVE.Headlight", headlightState);
        switchLight(headlight, headlightState);
    }
    shadowlight = headlight;
}

//void vvLighting::initMenuLight()
//{
//   static const LightDef menulightDefault =
//   {
//      {                                           // diffuse
//         1.0,      1.0,     1.0
//      },
//      {                                           // specular
//         1.0,      1.0,     1.0
//      },
//      {                                           // ambient
//         0.3,      0.3,     0.3
//      },
//      {                                           // position
//         0.0, -1000.0, 0.0, 1.0
//      },
//      {                                           // Spot: x,y,z,expo,angle
//         0.0,      1.0,    0.0, 0.0, 180.0
//      }
//   };
//   menulight = createLightSource("Menu",menulightDefault,true);
//   if (menulight)
//   {
//      addLight(menulight, vvSceneGraph::instance()->getMenuGroup(), vvSceneGraph::instance()->getMenuGroup());
//      switchLight(menulight, true);
//   }
//}

void vvLighting::initLampLight()
{
    static const LightDef spotlightDefault = {
        { // diffuse
          1.0f, 1.0f, 1.0f
        },
        { // specular
          1.0f, 1.0f, 1.0f
        },
        { // abmient
          0.2f, 0.2f, 0.2f
        },
        { // position
          0.0f, 0.0f, 0.0f, 1.0f
        },
        { // Spot: x,y,z,expo,angle
          0.0f, 1.0f, 0.0f, 1.0f, 30.0f
        }
    };

    spotlight = createLightSource("Lamp", spotlightDefault, true);
    if (spotlight)
    {
        //spotlightSpec = ((osg::Light *)spotlight->getLight())->getSpecular();
        const auto f = specularlightStrength;
      //  setSpecularLight(spotlight->getLight(), spotlightSpec, f);
        addLight(spotlight, vvSceneGraph::instance()->getHandTransform());
        // turn on/off spotlight according to covise.config setting
        // COVERConfig.SPOTLIGHT
        switchLight(spotlight, spotlightState);
    }
}

void vvLighting::initOtherLight()
{
    // ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    //  default values for Lights
    static const LightDef lightDefault = {
        { // diffuse
          0.5f, 0.5f, 0.5f
        },
        { // specular
          0.5f, 0.5f, 0.5f
        },
        { // abmient
          0.1f, 0.1f, 0.1f
        },
        { // position
          0.0f, -10000.0f, 0.0f, 1.0f
        },
        { // Spot: x,y,z,expo,angle
          0.0f, 0.0f, -1.0f, 0.0f, float(M_PI)
        }
    };

    // ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    //  Create Light 1  (overhead light)
    light1 = createLightSource("Light1", lightDefault, false);
    if (light1)
    {
       /* light1Spec = ((osg::Light*)light1->getLight())->getSpecular();
        const auto f = specularlightStrength;
        setSpecularLight(light1->getLight(), light1Spec, f);
        addLight(light1);
        switchLight(light1, true);
        otherlightsState = true;*/
    }

    // ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    //  Create Light 2  (overhead light)
    light2 = createLightSource("Light2", lightDefault, false);
    if (light2)
    {
       /* light2Spec = ((osg::Light*)light2->getLight())->getSpecular();
        const auto f = specularlightStrength;
        setSpecularLight(light2->getLight(), light2Spec, f);
        addLight(light2);
        switchLight(light2, true);
        otherlightsState = true;*/
    }
}

vsg::ref_ptr<vsg::Light>
vvLighting::createLightSource(const char *configName, const LightDef &def, bool force)
{
    const std::string base = std::string("VIVE.Lights.") + configName + ".";
    const bool diffuse = coCoviseConfig::isOn(base + "Diffuse", false);
    const bool position = coCoviseConfig::isOn(base + "Position", false);
    const bool spot = coCoviseConfig::isOn(base + "Spot", false);
    if (!force && !diffuse && !position && !spot &&
        !coCoviseConfig::isOn(base + "Ambient", false) &&
        !coCoviseConfig::isOn(base + "Specular", false))
        return {};

    vsg::dvec3 pos(def.pos.x, def.pos.y, def.pos.z);
    double w = def.pos.w;
    if (position) {
        const auto key = base + "Position";
        pos.set(coCoviseConfig::getFloat("x", key.c_str(), def.pos.x),
                coCoviseConfig::getFloat("y", key.c_str(), def.pos.y),
                coCoviseConfig::getFloat("z", key.c_str(), def.pos.z));
        w = coCoviseConfig::getFloat("w", key.c_str(), def.pos.w);
    }
    vsg::ref_ptr<vsg::Light> light;
    if (def.spot.angle > 0 && def.spot.angle < 180) {
        auto lamp = vsg::SpotLight::create();
        lamp->position = pos;
        lamp->direction.set(def.spot.x, def.spot.y, def.spot.z);
        double angle = def.spot.angle;
        if (spot) {
            const auto key = base + "Spot";
            lamp->direction.set(coCoviseConfig::getFloat("x", key.c_str(), def.spot.x),
                                coCoviseConfig::getFloat("y", key.c_str(), def.spot.y),
                                coCoviseConfig::getFloat("z", key.c_str(), def.spot.z));
            angle = coCoviseConfig::getFloat("angle", key.c_str(), def.spot.angle);
        }
        if (vsg::length(lamp->direction) == 0) lamp->direction.set(0, 1, 0);
        lamp->direction = vsg::normalize(lamp->direction);
        angle = std::max(1.0, std::min(89.0, angle));
        lamp->innerAngle = vsg::radians(angle * 0.75);
        lamp->outerAngle = vsg::radians(angle);
        lamp->radius = 1e20;
        light = lamp;
    } else if (w == 0) {
        auto sun = vsg::DirectionalLight::create();
        // The configured vector points toward the source.
        sun->direction = vsg::length(pos) > 0 ? -vsg::normalize(pos) : vsg::dvec3(0, 1, -1);
        light = sun;
    } else {
        auto point = vsg::PointLight::create();
        point->position = pos;
        point->radius = 1e20;
        light = point;
    }
    light->name = configName;
    light->color.set(def.diff.r, def.diff.g, def.diff.b);
    if (diffuse) {
        const auto key = base + "Diffuse";
        light->color.set(coCoviseConfig::getFloat("r", key.c_str(), def.diff.r),
                         coCoviseConfig::getFloat("g", key.c_str(), def.diff.g),
                         coCoviseConfig::getFloat("b", key.c_str(), def.diff.b));
    }
    light->intensity = 1.0f;
    return light;
}

int vvLighting::addLight(vsg::ref_ptr<vsg::Light>& ls, vsg::Group *parent, vsg::Node *root, const char *menuName)
{
    // fprintf(stderr, "add light: %p to %p lighting %p (num=%lu)\n",
    //      ls, parent, root, (unsigned long)lightList.size());
    if (!parent)
        parent = vvSceneGraph::instance()->getScene();

    if (!root)
        root = vvSceneGraph::instance()->getScene();
    lightList.push_back(Light(ls, root));
    auto &entry = lightList.back();
    entry.parent = parent;
    entry.visibility = vsg::Switch::create();
    entry.visibility->addChild(true, ls);
    parent->addChild(entry.visibility);

   /* osg::Light* light = ls->getLight();
    if (!light)
    {
        light = new osg::Light();
        ls->setLight(light);
    }*/

    //create LightMenu Switch to disable Light/ group of Lights
    if (menuName != NULL)
    {
        // check if we already have this menuentry
        multimap<string, vsg::Light *>::iterator it;
        it = m.find(menuName);
        if (it == m.end())
        {
            ui::Button *temp = new ui::Button(lightingMenu_, menuName);
            temp->setState(true);
            temp->setCallback([this, menuName](bool state){
                // menuItem must be in map
                // compare menuItem->getName with key in map and enable/disable linked lights
                pair<multimap<string, vsg::Light *>::iterator, multimap<string, vsg::Light *>::iterator> ppp;
                ppp = m.equal_range(menuName);
                for (multimap<string, vsg::Light *>::iterator it = ppp.first; it != ppp.second; ++it)
                {
                    switchLight(((*it).second), state);
                }
            });
        }

        // then add this light to the map
        m.insert(pair<string, vsg::Light *>(menuName, ls));
    }

    if (lightList.size() > 8)
    {
        cerr << "ERROR: ";
        cerr << "Too many lights " << (lightList.size()) << " only 8 are supported" << endl;
    }
   // light->setLightNum(lightList.size() - 1);

    switchLight(ls, true);

    return (int)lightList.size();
}

vsg::Light *vvLighting::removeLight(vsg::Light *ls)
{
    auto it = std::find_if(lightList.begin(), lightList.end(),
        [ls](const Light &entry) { return entry.source.get() == ls; });
    if (it == lightList.end()) return nullptr;
    if (it->parent) {
        auto &children = it->parent->children;
        children.erase(std::remove_if(children.begin(), children.end(),
            [&it](const vsg::ref_ptr<vsg::Node> &child) { return child.get() == it->visibility.get(); }), children.end());
    }
    for (auto mIt = m.begin(); mIt != m.end();) {
        if (mIt->second == ls) mIt = m.erase(mIt);
        else ++mIt;
    }
    lightList.erase(it);
    return ls;
}

void vvLighting::initMenu()
{
    // place the menu inside "view options
    lightingMenu_ = new ui::Menu(vv->viewOptionsMenu, "Lighting");

    auto shadowChoice = new ui::SelectionList(lightingMenu_, "Shadows");
    shadowChoice->append("No shadows");
    shadowChoice->append("Shadow texture");
    shadowChoice->append("Soft shadow map");
    shadowChoice->append("Standard shadow map");
    shadowChoice->append("LightSpacePerspectiveShadowMapVB");
    shadowChoice->append("LightSpacePerspectiveShadowMapCB");
    shadowChoice->append("LightSpacePerspectiveShadowMapDB");
    shadowChoice->append("Shadow map");
    shadowChoice->select(0);
    shadowChoice->setCallback([this](int idx){
        std::string t = "NoShadows";
        switch(idx)
        {
        case 1: t="ShadowTexture"; break;
        case 2: t="SoftShadowMap"; break;
        case 3: t="StandardShadowMap"; break;
        case 4: t="LightSpacePerspectiveShadowMapVB"; break;
        case 5: t="LightSpacePerspectiveShadowMapCB"; break;
        case 6: t="LightSpacePerspectiveShadowMapDB"; break;
        case 7: t="ShadowMap"; break;
        }
        //coVRShadowManager::instance()->setTechnique(t);
    });

    switchHeadlight_ = new ui::Button(lightingMenu_, "Headlight");
    switchHeadlight_->setState(headlightState);
    switchHeadlight_->setCallback([this](bool state){
        headlightState = state;
        switchLight(headlight, headlightState);

    });

    if (light1 || light2)
    {
        switchOtherlights_ = new ui::Button(lightingMenu_, "OtherLights");
        switchOtherlights_->setText("Other lights");
        switchOtherlights_->setState(otherlightsState);
        switchOtherlights_->setCallback([this](bool state){
            otherlightsState = state;
            switchOtherLights(otherlightsState);
        });
    }

    strengthSpecularlight_ = new ui::Slider(lightingMenu_, "SpecularLight");
    strengthSpecularlight_->setText("Specular light");
    strengthSpecularlight_->setValue(specularlightStrength);
    strengthSpecularlight_->setBounds(0., 2.);
    strengthSpecularlight_->setCallback([this](double value, bool released){
        specularlightStrength = (float)value;
        /*if (headlight)
            setSpecularLight(headlight->getLight(), headlightSpec, value);
        if (spotlight)
            setSpecularLight(spotlight->getLight(), spotlightSpec, value);
        if (light1)
            setSpecularLight(light1->getLight(), light1Spec, value);
        if (light2)
            setSpecularLight(light2->getLight(), light2Spec, value);*/
    });

    switchSpotlight_ = new ui::Button(lightingMenu_, "Spotlight");
    switchSpotlight_->setState(spotlightState);
    switchSpotlight_->setCallback([this](bool state){
        spotlightState = state;
        switchLight(spotlight, spotlightState);
    });
}

void vvLighting::switchOtherLights(bool on)
{
    for (unsigned int i = 0; i < lightList.size(); i++)
    {
        // if light has its own menuentry its in m
        bool in_m = false;
        for (multimap<string, vsg::Light *>::iterator it = m.begin(); it != m.end(); it++)
        {
            if (((*it).second) == lightList[i].source)
                in_m = true;
        }

        if (lightList[i].source != headlight
            && lightList[i].source != spotlight && !in_m
                                                   /*&& lightList[i].source != menulight*/)
            switchLight(lightList[i].source.get(), on);
    }
}

vsg::Light *vvLighting::switchLight(vsg::Light *ls, bool on, vsg::Node *limitToBranch)
{
    // Each registered light has a single scene-graph attachment.
    if (limitToBranch) return nullptr;
    auto it = std::find_if(lightList.begin(), lightList.end(),
        [ls](const Light &entry) { return entry.source.get() == ls; });
    if (it == lightList.end()) return nullptr;
    it->on = on;
    it->visibility->setAllChildren(on);
    return ls;
}

bool vvLighting::isLightEnabled(size_t ln) const
{
    if (ln >= lightList.size())
        return false;

    return lightList[ln].on;
}

void vvLighting::setShadowLight(vsg::Light *ls)
{
    shadowlight = ls; 
    //coVRShadowManager::instance()->setLight(ls);
}
