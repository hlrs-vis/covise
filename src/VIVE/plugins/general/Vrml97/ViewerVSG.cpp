/* This file is part of COVISE.
   License: LGPL 2+ */
#include "ViewerVSG.h"
#include "VrmlNodeTimesteps.h"
#include <core/vvPluginSupport.h>
#include <core/vvViewer.h>
#include <vrml97/vrml/VrmlScene.h>
#include <vrml97/vrml/VrmlNodeLight.h>
#include <vrml97/vrml/VrmlNodeLOD.h>
#include <vrml97/vrml/VrmlNodeSwitch.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace vive
{
namespace
{
void copyMatrix(const vsg::dmat4 &m, double *out)
{
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            out[c * 4 + r] = m[c][r];
}

vsg::dmat4 rotation(const float *r)
{
    if (!r || (r[0] == 0 && r[1] == 0 && r[2] == 0)) return {};
    return vsg::rotate(static_cast<double>(r[3]), vsg::normalize(vsg::dvec3(r[0], r[1], r[2])));
}

vsg::dmat4 translation(const float *v, double sign = 1)
{
    return v ? vsg::translate(vsg::dvec3(v[0], v[1], v[2]) * sign) : vsg::dmat4{};
}

void detach(vsg::Node *parent, vsg::Node *node)
{
    if (auto *group = dynamic_cast<vsg::Group *>(parent))
    {
        auto &children = group->children;
        children.erase(std::remove_if(children.begin(), children.end(),
            [node](const auto &child) { return child.get() == node; }), children.end());
    }
    else if (auto *sw = dynamic_cast<vsg::Switch *>(parent))
    {
        for (auto &child : sw->children)
            if (child.node.get() == node) { child.mask = vsg::MASK_OFF; child.node = vsg::Group::create(); }
    }
}
}

ViewerVSG::ViewerVSG(vrml::VrmlScene *scene, vsg::ref_ptr<vsg::Group> root)
    : Viewer(scene), root(root)
{
}

ViewerVSG::~ViewerVSG() = default;

bool ViewerVSG::update(double time)
{
    VrmlNodeTimesteps::update();
    bool updated = d_scene->update(time);
    bool lodViewChanged = hasLod &&
        (lastLodViewer != vv->getViewerMat() || lastLodBase != vv->getBaseMat());
    bool redrawNeeded = updated || d_scene->isModified() || !initialized || lodViewChanged;
    if (redrawNeeded) redraw();
    return redrawNeeded;
}

void ViewerVSG::redraw()
{
    stack.clear();
    root->children.clear();
    for (auto &entry : objects)
    {
        auto &parents = entry.second->parents;
        parents.erase(std::remove_if(parents.begin(), parents.end(),
            [this](const auto &p) { return p.get() == root.get(); }), parents.end());
    }
    d_scene->render(this);
    lastLodViewer = vv->getViewerMat();
    lastLodBase = vv->getBaseMat();
    initialized = true;
    if (changed)
    {
        vsg::ref_ptr<vsg::Node> node = root;
        vvViewer::instance()->compileNode(node);
        changed = false;
    }
}

vsg::Node *ViewerVSG::currentGroup() const
{
    return stack.empty() ? root.get() : stack.back()->node.get();
}

vsg::dmat4 ViewerVSG::currentMatrix() const
{
    vsg::dmat4 m;
    for (auto *entry : stack) m = m * entry->matrix;
    return m;
}

ViewerVSG::Object ViewerVSG::attach(vsg::ref_ptr<vsg::Node> child, bool switchNode)
{
    auto state = std::make_unique<ObjectState>();
    if (switchNode) state->node = vsg::Switch::create();
    else state->node = vsg::MatrixTransform::create();
    if (child) static_cast<vsg::Group *>(state->node.get())->addChild(child);
    attachToCurrent(*state);
    auto key = reinterpret_cast<Object>(state.get());
    objects.emplace(key, std::move(state));
    changed = true;
    return key;
}

void ViewerVSG::attachToCurrent(ObjectState &state)
{
    auto *parent = currentGroup();
    if (auto *sw = dynamic_cast<vsg::Switch *>(parent))
    {
        int choice = stack.back()->choice;
        if (choice < 0) return;
        while (sw->children.size() <= static_cast<size_t>(choice))
            sw->children.push_back({vsg::MASK_OFF, vsg::Group::create()});
        sw->children[choice].node = state.node;
        sw->children[choice].mask = vsg::MASK_ALL;
    }
    else if (auto *group = dynamic_cast<vsg::Group *>(parent))
    {
        auto &children = group->children;
        if (std::none_of(children.begin(), children.end(),
            [&state](const auto &child) { return child.get() == state.node.get(); }))
            group->addChild(state.node);
    }
    if (std::none_of(state.parents.begin(), state.parents.end(),
        [parent](const auto &p) { return p.get() == parent; }))
        state.parents.emplace_back(parent);
}

ViewerVSG::Object ViewerVSG::beginObject(const char *name, bool, vrml::VrmlNode *node)
{
    bool isLod = dynamic_cast<vrml::VrmlNodeLOD *>(node) != nullptr;
    bool isSwitch = dynamic_cast<vrml::VrmlNodeSwitch *>(node) || isLod;
    hasLod |= isLod;
    bool isLight = dynamic_cast<vrml::VrmlNodeLight *>(node) != nullptr;
    if (isSwitch || isLight)
    {
        auto &cache = isSwitch ? switchObjects : lightObjects;
        auto it = cache.find(node);
        if (it != cache.end())
        {
            auto *state = objects.at(it->second).get();
            attachToCurrent(*state);
            stack.push_back(state);
            if (isSwitch) setChoice(-1);
            return it->second;
        }
    }
    auto key = attach({}, isSwitch);
    auto *state = objects.at(key).get();
    if (isSwitch) switchObjects[node] = key;
    else if (isLight) lightObjects[node] = key;
    if (name) state->node->setValue("name", name);
    stack.push_back(state);
    return key;
}

void ViewerVSG::setChoice(int choice)
{
    if (stack.empty()) return;
    auto *state = stack.back();
    auto *sw = dynamic_cast<vsg::Switch *>(state->node.get());
    if (!sw) return;
    state->choice = choice;
    for (size_t i = 0; i < sw->children.size(); ++i)
    {
        auto mask = choice >= 0 && i == static_cast<size_t>(choice) && sw->children[i].node
            ? vsg::MASK_ALL : vsg::MASK_OFF;
        if (sw->children[i].mask != mask) { sw->children[i].mask = mask; changed = true; }
    }
}

void ViewerVSG::endObject()
{
    if (!stack.empty()) stack.pop_back();
}

ViewerVSG::Object ViewerVSG::insertReference(Object key)
{
    auto it = objects.find(key);
    if (it != objects.end())
    {
        auto &state = *it->second;
        attachToCurrent(state);
        changed = true;
    }
    return key;
}

void ViewerVSG::removeObject(Object key)
{
    auto it = objects.find(key);
    if (it == objects.end()) return;
    for (auto &parent : it->second->parents) detach(parent, it->second->node);
    // Cached children can be referenced again when their parent is rebuilt.
    // Release their references to the removed parent while keeping their nodes.
    for (auto &entry : objects)
    {
        auto &parents = entry.second->parents;
        parents.erase(std::remove_if(parents.begin(), parents.end(),
            [&it](const auto &parent) { return parent.get() == it->second->node.get(); }), parents.end());
    }
    for (auto light = lightObjects.begin(); light != lightObjects.end();)
        if (light->second == key) light = lightObjects.erase(light);
        else ++light;
    for (auto sw = switchObjects.begin(); sw != switchObjects.end();)
        if (sw->second == key) sw = switchObjects.erase(sw);
        else ++sw;
    objects.erase(it);
    changed = true;
}

ViewerVSG::Object ViewerVSG::setLight(vsg::ref_ptr<vsg::Node> node)
{
    if (stack.empty()) return 0;
    auto *state = stack.back();
    auto *group = dynamic_cast<vsg::Group *>(state->node.get());
    if (!group) return 0;
    group->children.clear();
    group->addChild(node);
    changed = true;
    return reinterpret_cast<Object>(state);
}

ViewerVSG::Object ViewerVSG::insertDirLight(float, float intensity, float *rgb, float *direction)
{
    auto light = vsg::DirectionalLight::create();
    light->intensity = intensity;
    if (rgb) light->color.set(rgb[0], rgb[1], rgb[2]);
    if (direction) light->direction.set(direction[0], direction[1], direction[2]);
    return setLight(light);
}

ViewerVSG::Object ViewerVSG::insertPointLight(float, float *, float *rgb, float intensity,
                                              float *position, float radius)
{
    auto light = vsg::PointLight::create();
    light->intensity = intensity;
    light->radius = radius;
    if (rgb) light->color.set(rgb[0], rgb[1], rgb[2]);
    if (position) light->position.set(position[0], position[1], position[2]);
    return setLight(light);
}

ViewerVSG::Object ViewerVSG::insertSpotLight(float, float *, float beamWidth, float *rgb,
    float cutOff, float *direction, float intensity, float *position, float radius)
{
    auto light = vsg::SpotLight::create();
    light->intensity = intensity;
    light->radius = radius;
    light->innerAngle = (std::min)(beamWidth, cutOff);
    light->outerAngle = cutOff;
    if (rgb) light->color.set(rgb[0], rgb[1], rgb[2]);
    if (position) light->position.set(position[0], position[1], position[2]);
    if (direction) light->direction.set(direction[0], direction[1], direction[2]);
    return setLight(light);
}

void ViewerVSG::removeChild(Object key)
{
    auto it = objects.find(key);
    if (it == objects.end()) return;
    detach(currentGroup(), it->second->node);
    auto &parents = it->second->parents;
    parents.erase(std::remove_if(parents.begin(), parents.end(),
        [this](const auto &p) { return p.get() == currentGroup(); }), parents.end());
    changed = true;
}

void ViewerVSG::setTransform(float *center, float *rot, float *scale, float *scaleRot, float *trans, bool)
{
    if (stack.empty()) return;
    auto s = scale ? vsg::scale(vsg::dvec3(scale[0], scale[1], scale[2])) : vsg::dmat4{};
    float inverseRot[4] = {0, 0, 1, 0};
    if (scaleRot) { std::copy(scaleRot, scaleRot + 4, inverseRot); inverseRot[3] = -inverseRot[3]; }
    auto m = translation(trans) * translation(center) * rotation(rot) * rotation(scaleRot)
        * s * rotation(inverseRot) * translation(center, -1);
    stack.back()->matrix = m;
    auto *transform = dynamic_cast<vsg::MatrixTransform *>(stack.back()->node.get());
    if (transform) transform->matrix = m;
    changed = true;
}

void ViewerVSG::getTransform(double *m) { copyMatrix(currentMatrix(), m); }
void ViewerVSG::getCurrentTransform(double *m) { getTransform(m); }
void ViewerVSG::getVrmlBaseMat(double *m) { copyMatrix(vv->getBaseMat(), m); }
void ViewerVSG::getViewerMat(double *m) { copyMatrix(vv->getViewerMat(), m); }
void ViewerVSG::transformPoints(int n, float *points)
{
    auto m = currentMatrix();
    for (int i = 0; i < n; ++i)
    {
        auto p = m * vsg::dvec3(points[3*i], points[3*i+1], points[3*i+2]);
        for (int j = 0; j < 3; ++j) points[3*i+j] = static_cast<float>(p[j]);
    }
}

void ViewerVSG::setColor(float r, float g, float b, float a)
{
    color.set(r, g, b, a);
    activeTexture = nullptr;
}
void ViewerVSG::setMaterial(float, float *diffuse, float *, float, float *, float transparency)
{
    activeTexture = nullptr;
    if (diffuse) color.set(diffuse[0], diffuse[1], diffuse[2], 1 - transparency);
}

ViewerVSG::TextureObject ViewerVSG::insertTexture(int w, int h, int components, bool, bool,
    unsigned char *pixels, const char *, bool, bool, int, int, int)
{
    if (!pixels || w <= 0 || h <= 0 || components < 1 || components > 4) return 0;
    auto image = vsg::ubvec4Array2D::create(w, h);
    image->properties.format = VK_FORMAT_R8G8B8A8_UNORM;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const auto *p = pixels + (y*w+x)*components;
            (*image)(x,y) = vsg::ubvec4(p[0], components > 2 ? p[1] : p[0],
                                       components > 2 ? p[2] : p[0],
                                       components == 2 ? p[1] : components == 4 ? p[3] : 255);
        }
    activeTexture = image;
    auto key = reinterpret_cast<TextureObject>(image.get());
    textures[key] = image;
    return key;
}

void ViewerVSG::insertTextureReference(TextureObject key, int, bool, int)
{
    auto it = textures.find(key);
    activeTexture = it == textures.end() ? vsg::ref_ptr<vsg::Data>{} : it->second;
}
void ViewerVSG::removeTextureObject(TextureObject key)
{
    auto it = textures.find(key);
    if (it != textures.end()) {
        if (activeTexture == it->second) activeTexture = nullptr;
        textures.erase(it);
    }
}

void ViewerVSG::setViewpoint(float *position, float *orientation, float field, float, float,
                             const char *, float)
{
    if (field < -1000) { haveViewpoint = false; return; }
    if (!position || !orientation) return;
    auto axis = vsg::dvec3(orientation[0], orientation[1], orientation[2]);
    auto rot = vsg::length(axis) > 0
        ? vsg::rotate(static_cast<double>(orientation[3]), vsg::normalize(axis)) : vsg::dmat4{};
    auto basis = vsg::rotate(1.5707963267948966, vsg::dvec3(1, 0, 0));
    auto target = basis * translation(position) * rot * vsg::inverse(basis);
    if (!haveViewpoint || target != lastViewpoint) {
        vv->setXformMat(vv->getViewerMat() * vsg::inverse(target));
        lastViewpoint = target;
        haveViewpoint = true;
    }
}

ViewerVSG::Object ViewerVSG::insertShell(unsigned int mask, int npoints, float *points,
    int nfaces, int *faces, float **tc, int *ntci, int **tci, float *normals, int nni, int *ni,
    float *colors, int nci, int *ci, const char *, int *, float **, int *)
{
    if (!points || !faces || npoints <= 0 || nfaces < 3) return 0;
    std::vector<vsg::vec3> vertices, normalValues;
    std::vector<vsg::vec4> colorValues;
    std::vector<vsg::vec2> uv;
    std::vector<int> polygon;
    int face = 0;
    auto emit = [&]() {
        if (polygon.size() < 3) { polygon.clear(); return; }
        auto point = [&](int pos) {
            int i = faces[pos];
            return vsg::vec3(points[3*i], points[3*i+1], points[3*i+2]);
        };
        auto p0 = point(polygon[0]), p1 = point(polygon[1]), p2 = point(polygon[2]);
        auto n = vsg::cross(p1 - p0, p2 - p0);
        if (vsg::length(n) > 0) n = vsg::normalize(n);
        if (!(mask & MASK_CCW)) n = -n;
        auto index = [&](int pos, int count, int *indices, bool perVertex) {
            if (!indices || count <= 0) return perVertex ? faces[pos] : face;
            int k = count >= nfaces ? pos : face;
            return k < count && indices[k] >= 0 ? indices[k] : (perVertex ? faces[pos] : face);
        };
        for (size_t j = 1; j + 1 < polygon.size(); ++j)
        {
            int positions[] = {polygon[0], polygon[j], polygon[j+1]};
            if (!(mask & MASK_CCW)) std::swap(positions[1], positions[2]);
            for (int pos : positions)
            {
                vertices.push_back(point(pos));
                int normalIndex = index(pos, nni, ni, mask & MASK_NORMAL_PER_VERTEX);
                normalValues.push_back(normals && normalIndex >= 0
                    ? vsg::vec3(normals[3*normalIndex], normals[3*normalIndex+1], normals[3*normalIndex+2]) : n);
                int ciIndex = index(pos, nci, ci, mask & MASK_COLOR_PER_VERTEX);
                int components = mask & MASK_COLOR_RGBA ? 4 : 3;
                colorValues.push_back(colors && ciIndex >= 0
                    ? vsg::vec4(colors[components*ciIndex], colors[components*ciIndex+1], colors[components*ciIndex+2],
                                components == 4 ? colors[components*ciIndex+3] : 1) : color);
                if (activeTexture && tc && tc[0]) {
                    int ti = index(pos, ntci ? ntci[0] : 0, tci ? tci[0] : nullptr, true);
                    uv.emplace_back(tc[0][2*ti], tc[0][2*ti+1]);
                }
            }
        }
        polygon.clear();
    };
    for (int i = 0; i < nfaces; ++i)
    {
        if (faces[i] < 0) { emit(); ++face; }
        else if (faces[i] < npoints) polygon.push_back(i);
    }
    emit();
    return mesh(vertices, normalValues, colorValues, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, uv);
}

ViewerVSG::Object ViewerVSG::mesh(const std::vector<vsg::vec3> &vertices,
    const std::vector<vsg::vec3> &normalValues, const std::vector<vsg::vec4> &colorValues,
    VkPrimitiveTopology topology, const std::vector<vsg::vec2> &uv)
{
    if (vertices.empty()) return 0;
    auto va = vsg::vec3Array::create(vertices.size());
    auto na = vsg::vec3Array::create(vertices.size());
    auto ca = vsg::vec4Array::create(vertices.size());
    std::copy(vertices.begin(), vertices.end(), va->begin());
    std::copy(normalValues.begin(), normalValues.end(), na->begin());
    std::copy(colorValues.begin(), colorValues.end(), ca->begin());
    auto pipeline = vsg::GraphicsPipelineConfigurator::create(vsg::createPhongShaderSet());
    if (topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST)
        pipeline->pipelineStates.push_back(vsg::InputAssemblyState::create(topology));
    if (vv->options) pipeline->assignInheritedState(vv->options->inheritedState);
    pipeline->enableArray("vsg_Vertex", VK_VERTEX_INPUT_RATE_VERTEX, sizeof(vsg::vec3), VK_FORMAT_R32G32B32_SFLOAT);
    pipeline->enableArray("vsg_Normal", VK_VERTEX_INPUT_RATE_VERTEX, sizeof(vsg::vec3), VK_FORMAT_R32G32B32_SFLOAT);
    pipeline->enableArray("vsg_Color", VK_VERTEX_INPUT_RATE_VERTEX, sizeof(vsg::vec4), VK_FORMAT_R32G32B32A32_SFLOAT);
    auto material = vsg::PhongMaterialValue::create();
    material->value().diffuse = vsg::vec4(1, 1, 1, 1);
    pipeline->assignDescriptor("material", material);
    vsg::ref_ptr<vsg::vec2Array> texcoords;
    if (activeTexture) {
        texcoords = vsg::vec2Array::create(vertices.size());
        if (uv.size() == vertices.size()) std::copy(uv.begin(), uv.end(), texcoords->begin());
        else {
            vsg::vec3 lo = vertices.front(), hi = vertices.front();
            for (const auto &v : vertices)
                for (int j = 0; j < 3; ++j) {
                    lo[j] = (std::min)(lo[j], v[j]); hi[j] = (std::max)(hi[j], v[j]);
                }
            int axes[] = {0, 1, 2};
            std::sort(axes, axes + 3, [&](int a, int b) { return hi[a]-lo[a] > hi[b]-lo[b]; });
            for (size_t i = 0; i < vertices.size(); ++i)
                for (int j = 0; j < 2; ++j) {
                    int a = axes[j];
                    (*texcoords)[i][j] = hi[a] > lo[a] ? (vertices[i][a]-lo[a])/(hi[a]-lo[a]) : 0;
                }
        }
        pipeline->enableArray("vsg_TexCoord0", VK_VERTEX_INPUT_RATE_VERTEX, sizeof(vsg::vec2), VK_FORMAT_R32G32_SFLOAT);
        pipeline->assignTexture("diffuseMap", activeTexture);
    }
    pipeline->init();
    auto state = vsg::StateGroup::create();
    pipeline->copyTo(state, vv->options ? vv->options->sharedObjects : vsg::ref_ptr<vsg::SharedObjects>{});
    auto draw = vsg::VertexDraw::create();
    vsg::DataList arrays{va, na, ca};
    if (texcoords) arrays.push_back(texcoords);
    draw->assignArrays(arrays);
    draw->vertexCount = static_cast<uint32_t>(vertices.size());
    draw->instanceCount = 1;
    state->addChild(draw);
    return attach(state);
}

ViewerVSG::Object ViewerVSG::insertLineSet(int count, float *points, int nindices, int *indices,
    bool perVertex, float *colors, int components, int ncolors, int *colorIndices, const char *)
{
    if (!points || !indices || count <= 0) return 0;
    std::vector<vsg::vec3> vertices, normals;
    std::vector<vsg::vec4> values;
    int previous = -1, line = 0, previousPos = 0;
    auto add = [&](int pos) {
        int i = indices[pos];
        vertices.emplace_back(points[3*i], points[3*i+1], points[3*i+2]);
        normals.emplace_back(0, 0, 1);
        int ci = perVertex ? i : line;
        if (colorIndices && ncolors > 0) {
            int k = ncolors >= nindices && perVertex ? pos : line;
            if (k < ncolors && colorIndices[k] >= 0) ci = colorIndices[k];
        }
        values.push_back(colors && ci >= 0 && components >= 3
            ? vsg::vec4(colors[components*ci], colors[components*ci+1], colors[components*ci+2],
                        components == 4 ? colors[components*ci+3] : 1) : color);
    };
    for (int p = 0; p < nindices; ++p) {
        int i = indices[p];
        if (i < 0 || i >= count) { previous = -1; ++line; continue; }
        if (previous >= 0) { add(previousPos); add(p); }
        previous = i;
        previousPos = p;
    }
    return mesh(vertices, normals, values, VK_PRIMITIVE_TOPOLOGY_LINE_LIST);
}
ViewerVSG::Object ViewerVSG::insertPointSet(int count, float *points, float *colors, int components)
{
    if (!points || count <= 0) return 0;
    std::vector<vsg::vec3> vertices, normals;
    std::vector<vsg::vec4> values;
    for (int i = 0; i < count; ++i) {
        vertices.emplace_back(points[3*i], points[3*i+1], points[3*i+2]);
        normals.emplace_back(0, 0, 1);
        values.push_back(colors && components >= 3
            ? vsg::vec4(colors[components*i], colors[components*i+1], colors[components*i+2],
                        components == 4 ? colors[components*i+3] : 1) : color);
    }
    return mesh(vertices, normals, values, VK_PRIMITIVE_TOPOLOGY_POINT_LIST);
}
}
