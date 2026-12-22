/* This file is part of COVISE.
   License: LGPL 2+ */
#pragma once

#include "Vrml97VIVEExport.h"
#include <vrml97/vrml/config.h>
#include <vrml97/vrml/Viewer.h>
#include <vsg/all.h>
#include <memory>
#include <unordered_map>
#include <vector>

namespace vive
{
class VRML97VIVE_EXPORT ViewerVSG : public vrml::Viewer
{
public:
    ViewerVSG(vrml::VrmlScene *scene, vsg::ref_ptr<vsg::Group> root);
    ~ViewerVSG() override;
    ViewerVSG(const ViewerVSG &) = delete;
    ViewerVSG &operator=(const ViewerVSG &) = delete;
    bool update(double time);
    void redraw();
    void getViewerMat(double *) override;
    void getVrmlBaseMat(double *) override;
    void getCurrentTransform(double *) override;
    int getRenderMode() override { return RENDER_MODE_DRAW; }
    double getFrameRate() override { return 0; }
    Object beginObject(const char *, bool, vrml::VrmlNode *) override;
    void endObject() override;
    Object insertBumpMapping() override { return 0; }
    Object insertWave(float, float, float, float, float, float, float *, float, float, float, float *, float *, float *, const char *) override { return 0; }
    Object insertBackground(int, float *, float *, int, float *, float *, int *, unsigned char **) override { return 0; }
    Object insertLineSet(int, float *, int, int *, bool, float *, int, int, int *, const char *) override;
    Object insertPointSet(int, float *, float *, int) override;
    Object insertShell(unsigned int, int, float *, int, int *, float **, int *, int **,
                       float *, int, int *, float *, int, int *, const char *,
                       int *, float **, int *) override;
    Object insertText(int *, float, int, char **, const char *) override { return 0; }
    Object insertDirLight(float, float, float *, float *) override;
    Object insertPointLight(float, float *, float *, float, float *, float) override;
    Object insertSpotLight(float, float *, float, float *, float, float *, float, float *, float) override;
    Object insertReference(Object) override;
    void removeObject(Object) override;
    void removeChild(Object) override;
    void enableLighting(bool) override {}
    void setFog(float *, float, const char *) override {}
    void setColor(float, float, float, float = 1) override;
    void setMaterial(float, float *, float *, float, float *, float) override;
    void setMaterialMode(int, bool) override {}
    void setSensitive(void *) override {}
    TextureObject insertTexture(int, int, int, bool, bool, unsigned char *, const char *, bool, bool, int, int, int) override;
    TextureObject insertMovieTexture(char *, vrml::movieProperties *, int, bool, bool, int, int, int) override { return 0; }
    TextureObject insertCubeTexture(int, int, int, bool, bool, unsigned char *, unsigned char *, unsigned char *,
                                    unsigned char *, unsigned char *, unsigned char *, bool, int) override { return 0; }
    void insertMovieReference(TextureObject, int, bool, int) override {}
    void insertTextureReference(TextureObject, int, bool, int) override;
    void insertCubeTextureReference(TextureObject, int, int) override {}
    void removeTextureObject(TextureObject) override;
    void removeCubeTextureObject(TextureObject) override {}
    void setTextureTransform(float *, float, float *, float *) override {}
    void setTransform(float *, float *, float *, float *, float *, bool) override;
    void unsetTransform(float *, float *, float *, float *, float *) override {}
    void setClip(float *, float *, int, bool) override {}
    void setShadow(const std::string &) override {}
    void getTransform(double *) override;
    void setBillboardTransform(float *) override {}
    void unsetBillboardTransform(float *) override {}
    void setViewpoint(float *, float *, float, float, float, const char *, float) override;
    void transformPoints(int, float *) override;
    void setChoice(int) override;

private:
    struct ObjectState
    {
        vsg::ref_ptr<vsg::Node> node;
        std::vector<vsg::ref_ptr<vsg::Node>> parents;
        vsg::dmat4 matrix;
        int choice = -1;
    };
    Object attach(vsg::ref_ptr<vsg::Node> node, bool switchNode = false);
    void attachToCurrent(ObjectState &state);
    Object setLight(vsg::ref_ptr<vsg::Node> node);
    Object mesh(const std::vector<vsg::vec3> &, const std::vector<vsg::vec3> &,
                const std::vector<vsg::vec4> &, VkPrimitiveTopology,
                const std::vector<vsg::vec2> & = {});
    void attachObject(ObjectState &object);
    vsg::Node *currentGroup() const;
    vsg::dmat4 currentMatrix() const;
    vsg::ref_ptr<vsg::Group> root;
    std::unordered_map<Object, std::unique_ptr<ObjectState>> objects;
    std::unordered_map<vrml::VrmlNode *, Object> lightObjects;
    std::unordered_map<vrml::VrmlNode *, Object> switchObjects;
    std::vector<ObjectState *> stack;
    vsg::vec4 color{0.8f, 0.8f, 0.8f, 1};
    vsg::ref_ptr<vsg::Data> activeTexture;
    std::unordered_map<TextureObject, vsg::ref_ptr<vsg::Data>> textures;
    vsg::dmat4 lastViewpoint;
    vsg::dmat4 lastLodViewer, lastLodBase;
    bool haveViewpoint = false;
    bool hasLod = false;
    bool changed = false;
    bool initialized = false;
};
}
