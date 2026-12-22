/* This file is part of COVISE.
   License: LGPL 2+ */
#pragma once
#include <core/vvPlugin.h>
#include <memory>
#include <map>
#include <string>

namespace vive
{
class ViewerVSG;
class SystemVIVE;

class Vrml97PluginVIVE : public vvPlugin
{
public:
    Vrml97PluginVIVE();
    ~Vrml97PluginVIVE() override;
    bool init() override;
    bool update() override;
    static int loadUrl(const Url &, vsg::Group *, const char *);
    static int loadFile(const char *, vsg::Group *, const char *);
    static int unloadFile(const char *, const char *);
private:
    struct World;
    static Vrml97PluginVIVE *instance;
    std::unique_ptr<SystemVIVE> system;
    std::map<std::string, std::unique_ptr<World>> worlds;
    bool registered = false;
};
}
