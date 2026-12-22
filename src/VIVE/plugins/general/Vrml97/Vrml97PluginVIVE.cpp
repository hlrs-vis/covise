/* This file is part of COVISE.
   License: LGPL 2+ */
#include "Vrml97PluginVIVE.h"
#include "ViewerVSG.h"
#include "SystemVIVE.h"
#include "Vrml97VIVE.h"
#include <core/vvFileManager.h>
#include <core/vvPluginSupport.h>
#include <vrml97/vrml/VrmlScene.h>
#include <vsg/nodes/MatrixTransform.h>
#include <algorithm>

namespace vive
{
namespace
{
const FileHandler handlers[] = {
    {Vrml97PluginVIVE::loadUrl, Vrml97PluginVIVE::loadFile, Vrml97PluginVIVE::unloadFile, "wrl"},
    {Vrml97PluginVIVE::loadUrl, Vrml97PluginVIVE::loadFile, Vrml97PluginVIVE::unloadFile, "vrml"},
    {Vrml97PluginVIVE::loadUrl, Vrml97PluginVIVE::loadFile, Vrml97PluginVIVE::unloadFile, "vrml.gz"},
    {Vrml97PluginVIVE::loadUrl, Vrml97PluginVIVE::loadFile, Vrml97PluginVIVE::unloadFile, "wrl.gz"},
    {Vrml97PluginVIVE::loadUrl, Vrml97PluginVIVE::loadFile, Vrml97PluginVIVE::unloadFile, "wrz"},
    {Vrml97PluginVIVE::loadUrl, Vrml97PluginVIVE::loadFile, Vrml97PluginVIVE::unloadFile, "x3dv"},
    {Vrml97PluginVIVE::loadUrl, Vrml97PluginVIVE::loadFile, Vrml97PluginVIVE::unloadFile, "x3dv.gz"},
    {Vrml97PluginVIVE::loadUrl, Vrml97PluginVIVE::loadFile, Vrml97PluginVIVE::unloadFile, "x3dvz"}
};
}
struct Vrml97PluginVIVE::World
{
    vsg::ref_ptr<vsg::Group> parent;
    vsg::ref_ptr<vsg::MatrixTransform> root;
    SystemVIVE *system = nullptr;
    std::unique_ptr<vrml::VrmlScene> scene;
    std::unique_ptr<ViewerVSG> viewer;
    ~World()
    {
        viewer.reset();
        if (system && scene) system->removeScene(scene.get());
        scene.reset();
        if (parent && root)
        {
            auto &children = parent->children;
            children.erase(std::remove_if(children.begin(), children.end(),
                [this](const auto &node) { return node.get() == root.get(); }), children.end());
        }
    }
};
Vrml97PluginVIVE *Vrml97PluginVIVE::instance = nullptr;
Vrml97PluginVIVE::Vrml97PluginVIVE() : vvPlugin("Vrml97") {}
Vrml97PluginVIVE::~Vrml97PluginVIVE()
{
    if (registered)
        for (const auto &handler : handlers)
            vvFileManager::instance()->unregisterFileHandler(&handler);
    worlds.clear();
    if (vrml::System::the == system.get()) vrml::System::the = nullptr;
    system.reset();
    if (instance == this) instance = nullptr;
}
bool Vrml97PluginVIVE::init()
{
    if (instance || vrml::System::the) return false;
    system = std::make_unique<SystemVIVE>();
    vrml::System::the = system.get();
    instance = this;
    // Initialize the runtime's standard node types before accepting files.
    registerVrml97Nodes();
    for (const auto &handler : handlers) vvFileManager::instance()->registerFileHandler(&handler);
    registered = true;
    return true;
}
int Vrml97PluginVIVE::loadUrl(const Url &url, vsg::Group *parent, const char *key)
{
    return loadFile(url.str().c_str(), parent, key);
}
int Vrml97PluginVIVE::loadFile(const char *file, vsg::Group *parent, const char *)
{
    if (!instance || !file || !*file) return -1;
    auto world = std::make_unique<World>();
    world->system = instance->system.get();
    world->scene = std::make_unique<vrml::VrmlScene>(file, nullptr);
    if (!world->scene->loadSucceeded()) return -1;
    if (parent) world->parent = parent;
    else world->parent = vv->getObjectsRoot();
    world->root = vsg::MatrixTransform::create();
    // VRML uses Y up, while the VIVE scene uses Z up.
    world->root->matrix = vsg::rotate(1.5707963267948966, vsg::dvec3(1, 0, 0));
    world->root->setValue("name", file);
    world->viewer = std::make_unique<ViewerVSG>(world->scene.get(), world->root);
    world->viewer->update(instance->system->time());
    instance->worlds.erase(file);
    world->parent->addChild(world->root);
    instance->worlds[file] = std::move(world);
    return 0;
}
int Vrml97PluginVIVE::unloadFile(const char *file, const char *)
{
    if (!instance || !file) return -1;
    return instance->worlds.erase(file) ? 0 : -1;
}
bool Vrml97PluginVIVE::update()
{
    bool changed = false;
    if (system) system->update();
    for (auto &entry : worlds)
        changed |= entry.second->viewer->update(system->time());
    return changed;
}
}
VIVEPLUGIN(vive::Vrml97PluginVIVE)
