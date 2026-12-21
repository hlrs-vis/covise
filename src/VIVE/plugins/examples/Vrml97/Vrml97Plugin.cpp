/* This file is part of COVISE.
   License: LGPL 2+ */
#include "Vrml97Plugin.h"
#include "ViewerVSG.h"
#include "SystemVIVE.h"
#include <core/vvFileManager.h>
#include <core/vvPluginSupport.h>
#include <vrml97/vrml/VrmlScene.h>
#include <vrml97/vrml/VrmlNamespace.h>
#include <vsg/nodes/MatrixTransform.h>
#include <algorithm>

namespace vive
{
namespace
{
const FileHandler handlers[] = {
    {Vrml97Plugin::loadUrl, Vrml97Plugin::loadFile, Vrml97Plugin::unloadFile, "wrl"},
    {Vrml97Plugin::loadUrl, Vrml97Plugin::loadFile, Vrml97Plugin::unloadFile, "vrml"},
    {Vrml97Plugin::loadUrl, Vrml97Plugin::loadFile, Vrml97Plugin::unloadFile, "vrml.gz"},
    {Vrml97Plugin::loadUrl, Vrml97Plugin::loadFile, Vrml97Plugin::unloadFile, "wrl.gz"},
    {Vrml97Plugin::loadUrl, Vrml97Plugin::loadFile, Vrml97Plugin::unloadFile, "wrz"},
    {Vrml97Plugin::loadUrl, Vrml97Plugin::loadFile, Vrml97Plugin::unloadFile, "x3dv"},
    {Vrml97Plugin::loadUrl, Vrml97Plugin::loadFile, Vrml97Plugin::unloadFile, "x3dv.gz"},
    {Vrml97Plugin::loadUrl, Vrml97Plugin::loadFile, Vrml97Plugin::unloadFile, "x3dvz"}
};
}
struct Vrml97Plugin::World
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
Vrml97Plugin *Vrml97Plugin::instance = nullptr;
Vrml97Plugin::Vrml97Plugin() : vvPlugin("Vrml97") {}
Vrml97Plugin::~Vrml97Plugin()
{
    if (registered)
        for (const auto &handler : handlers)
            vvFileManager::instance()->unregisterFileHandler(&handler);
    worlds.clear();
    if (vrml::System::the == system.get()) vrml::System::the = nullptr;
    system.reset();
    if (instance == this) instance = nullptr;
}
bool Vrml97Plugin::init()
{
    if (instance || vrml::System::the) return false;
    system = std::make_unique<SystemVIVE>();
    vrml::System::the = system.get();
    instance = this;
    // Initialize the runtime's standard node types before accepting files.
    vrml::VrmlNamespace namespaceInitializer;
    for (const auto &handler : handlers) vvFileManager::instance()->registerFileHandler(&handler);
    registered = true;
    return true;
}
int Vrml97Plugin::loadUrl(const Url &url, vsg::Group *parent, const char *key)
{
    return loadFile(url.str().c_str(), parent, key);
}
int Vrml97Plugin::loadFile(const char *file, vsg::Group *parent, const char *)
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
int Vrml97Plugin::unloadFile(const char *file, const char *)
{
    if (!instance || !file) return -1;
    return instance->worlds.erase(file) ? 0 : -1;
}
bool Vrml97Plugin::update()
{
    bool changed = false;
    if (system) system->update();
    for (auto &entry : worlds)
        changed |= entry.second->viewer->update(system->time());
    return changed;
}
}
VIVEPLUGIN(vive::Vrml97Plugin)
