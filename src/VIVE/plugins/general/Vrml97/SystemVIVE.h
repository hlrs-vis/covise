/* This file is part of COVISE.
   License: LGPL 2+ */
#pragma once
#include <cstdint>
#include <vrml97/vrml/config.h>
#include <vrml97/vrml/System.h>
#include <core/ui/Owner.h>
#include <map>

namespace vive
{
namespace ui { class Button; }

class SystemVIVE : public vrml::System, public ui::Owner
{
public:
    SystemVIVE();
    ~SystemVIVE() override;
    double time() override;
    std::string remoteFetch(const std::string &) override;
    int getFileId(const std::string &) override;
    bool loadUrl(const char *, int, char **) override;
    void setSyncMode(const char *) override {}
    bool isMaster() override;
    void becomeMaster() override {}
    void setTimeStep(int) override {}
    void setActivePerson(int) override {}
    opencover::audio::Player *getPlayer() override { return nullptr; }
    vrml::VrmlMessage *newMessage(size_t n) override { return new vrml::VrmlMessage(n); }
    void sendAndDeleteMessage(vrml::VrmlMessage *m) override { delete m; }
    bool hasRemoteConnection() override { return false; }
    void setHeadlight(bool) override {}
    void addViewpoint(vrml::VrmlScene *, vrml::VrmlNodeViewpoint *) override;
    bool removeViewpoint(vrml::VrmlScene *, const vrml::VrmlNodeViewpoint *) override;
    bool setViewpoint(vrml::VrmlScene *, const vrml::VrmlNodeViewpoint *) override;
    void setCurrentFile(const char *) override {}
    void setMenuVisibility(bool) override {}
    void createMenu() override {}
    void destroyMenu() override;
    void removeScene(vrml::VrmlScene *);
    void setNavigationType(std::string) override;
    void setNavigationStepSize(double) override {}
    void setNavigationDriveSpeed(double) override {}
    void setNearFar(float, float) override;
    bool getViewerPositionAndOrientation(float *, float *) override;
    bool getLocalViewerPositionAndOrientation(float *, float *) override;
    bool getViewerFeetPositionAndOrientation(float *, float *) override;
    bool getPositionAndOrientationFromMatrix(const double *, float *, float *) override;
    void transformByMatrix(const double *, float *, float *) override;
    void getInvBaseMat(double *) override;
    void getPositionAndOrientationOfOrigin(const double *, float *, float *) override;
private:
    struct ViewpointEntry { vrml::VrmlScene *scene; ui::Button *button; };
    std::map<const vrml::VrmlNodeViewpoint *, ViewpointEntry> viewpoints;
    unsigned int nextViewpoint = 0;
};
}
