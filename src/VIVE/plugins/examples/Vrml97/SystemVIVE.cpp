/* This file is part of COVISE.
   License: LGPL 2+ */
#include "SystemVIVE.h"
#include <core/vvPluginSupport.h>
#include <core/vvFileManager.h>
#include <core/vvMSController.h>
#include <core/vvNavigationManager.h>
#include <core/vvConfig.h>
#include <core/ui/Button.h>
#include <core/ui/Menu.h>
#include <vrml97/vrml/VrmlNodeViewpoint.h>
#include <vrml97/vrml/VrmlSFBool.h>
#include <vsg/all.h>
#include <algorithm>
#include <cmath>

namespace vive
{
namespace
{
vsg::dmat4 matrixFromArray(const double *a)
{
    vsg::dmat4 m;
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) m[c][r] = a[4*c+r];
    return m;
}
void matrixToArray(const vsg::dmat4 &m, double *a)
{
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) a[4*c+r] = m[c][r];
}
bool extract(const vsg::dmat4 &m, float *pos, float *ori)
{
    vsg::dvec3 t, s;
    vsg::dquat q;
    if (!vsg::decompose(m, t, q, s)) return false;
    if (pos) for (int i = 0; i < 3; ++i) pos[i] = static_cast<float>(t[i]);
    if (ori)
    {
        double w = (std::max)(-1.0, (std::min)(1.0, q.w));
        double sinHalf = std::sqrt((std::max)(0.0, 1 - w*w));
        ori[0] = sinHalf > 1e-8 ? static_cast<float>(q.x / sinHalf) : 0;
        ori[1] = sinHalf > 1e-8 ? static_cast<float>(q.y / sinHalf) : 0;
        ori[2] = sinHalf > 1e-8 ? static_cast<float>(q.z / sinHalf) : 1;
        ori[3] = static_cast<float>(2 * std::acos(w));
    }
    return true;
}
}
SystemVIVE::SystemVIVE() : ui::Owner("Vrml97", vv->ui) {}
SystemVIVE::~SystemVIVE()
{
    for (auto &entry : viewpoints) delete entry.second.button;
}
double SystemVIVE::time() { return vv->frameTime(); }
std::string SystemVIVE::remoteFetch(const std::string &url) { return vvFileManager::instance()->findOrGetFile(url); }
int SystemVIVE::getFileId(const std::string &url) { return static_cast<int>(vvFileManager::instance()->getFileId(url)); }
bool SystemVIVE::loadUrl(const char *url, int, char **) {
    if (!url) return false;
    vvFileManager::instance()->loadFile(url);
    return true;
}
bool SystemVIVE::isMaster() { return vvMSController::instance()->isMaster(); }
void SystemVIVE::addViewpoint(vrml::VrmlScene *scene, vrml::VrmlNodeViewpoint *vp)
{
    if (!vp || viewpoints.count(vp)) return;
    auto *button = new ui::Button("Viewpoint" + std::to_string(nextViewpoint++), this);
    button->setText(*vp->description() ? vp->description() : vp->name());
    button->setCallback([vp](bool on) {
        if (on) {
            vrml::VrmlSFBool bind(true);
            vp->eventIn(System::the->time(), "set_bind", &bind);
        }
    });
    vv->viewOptionsMenu->add(button);
    viewpoints[vp] = {scene, button};
}
bool SystemVIVE::removeViewpoint(vrml::VrmlScene *, const vrml::VrmlNodeViewpoint *vp)
{
    auto it = viewpoints.find(vp);
    if (it == viewpoints.end()) return false;
    delete it->second.button;
    viewpoints.erase(it);
    return true;
}
bool SystemVIVE::setViewpoint(vrml::VrmlScene *, const vrml::VrmlNodeViewpoint *vp)
{
    for (auto &entry : viewpoints) entry.second.button->setState(entry.first == vp);
    return viewpoints.count(vp) != 0;
}
void SystemVIVE::destroyMenu() {}
void SystemVIVE::removeScene(vrml::VrmlScene *scene)
{
    for (auto it = viewpoints.begin(); it != viewpoints.end();) {
        if (it->second.scene == scene) {
            delete it->second.button;
            it = viewpoints.erase(it);
        } else ++it;
    }
}
void SystemVIVE::setNavigationType(std::string type) { vvNavigationManager::instance()->setNavMode(type); }
void SystemVIVE::setNearFar(float n, float f) { vvConfig::instance()->setNearFar(n, f); }
bool SystemVIVE::getViewerPositionAndOrientation(float *p, float *o)
{ return extract(vv->getInvBaseMat() * vv->getViewerMat(), p, o); }
bool SystemVIVE::getLocalViewerPositionAndOrientation(float *p, float *o)
{ return extract(vv->getViewerMat(), p, o); }
bool SystemVIVE::getViewerFeetPositionAndOrientation(float *p, float *o)
{ return getViewerPositionAndOrientation(p, o); }
bool SystemVIVE::getPositionAndOrientationFromMatrix(const double *m, float *p, float *o)
{ return m && extract(matrixFromArray(m), p, o); }
void SystemVIVE::getInvBaseMat(double *m) { matrixToArray(vv->getInvBaseMat(), m); }
void SystemVIVE::getPositionAndOrientationOfOrigin(const double *m, float *p, float *o)
{ getPositionAndOrientationFromMatrix(m, p, o); }
void SystemVIVE::transformByMatrix(const double *m, float *p, float *o)
{
    if (!m || !p || !o) return;
    auto transform = vsg::translate(vsg::dvec3(p[0], p[1], p[2]))
        * vsg::rotate(static_cast<double>(o[3]), vsg::dvec3(o[0], o[1], o[2]));
    extract(vsg::inverse(matrixFromArray(m)) * transform, p, o);
}
}
