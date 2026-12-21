/* This file is part of COVISE.
   License: LGPL 2+ */

#include "SimpleRopePlugin.h"
#include <core/vvPluginSupport.h>
#include <core/vvViewer.h>
#include <core/ui/Action.h>
#include <core/ui/FileBrowser.h>
#include <core/ui/Menu.h>
#include <core/ui/Owner.h>
#include <core/ui/SelectionList.h>
#include <core/ui/Slider.h>
#include <vsg/nodes/MatrixTransform.h>
#include <vsg/nodes/StateGroup.h>
#include <vsg/nodes/VertexIndexDraw.h>
#include <vsg/state/material.h>
#include <vsg/state/material.h>
#include <vsg/utils/GraphicsPipelineConfigurator.h>
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace vive
{
namespace
{
constexpr double pi = 3.14159265358979323846;

// The outer strands follow a helix around the central strand. Each outer
// wire follows a second helix in the moving frame of its strand.
vsg::ref_ptr<vsg::Node> makeWire(const RopeModel &model, int s, int w)
{
    const double end = model.length * model.strandLength[s] * model.wireLength[s][w];
    if (end <= 0) return {};
    const double ropeRate = 2 * pi / model.ropeTwist;
    const double wireRate = 2 * pi / model.strandTwist;
    auto center = [&](double z) {
        double angle = s == 6 ? 0 : 2 * pi * s / 6 + z * ropeRate;
        vsg::dvec3 radial(std::cos(angle), std::sin(angle), 0);
        vsg::dvec3 base(0, 0, z);
        vsg::dvec3 tangent(0, 0, 1);
        if (s != 6) {
            base += radial * 60.0;
            tangent = vsg::normalize(vsg::dvec3(-60 * ropeRate * std::sin(angle),
                                                60 * ropeRate * std::cos(angle), 1));
        }
        if (w == 6) return base;
        const auto side = vsg::cross(tangent, radial);
        const double phase = 2 * pi * w / 6 + z * wireRate;
        return base + (radial * std::cos(phase) + side * std::sin(phase)) * 20.0;
    };

    const int rings = std::min(2048, std::max(100, static_cast<int>(
        std::ceil(end * (std::abs(ropeRate) + std::abs(wireRate)) * 16 / (2 * pi)))));
    constexpr int sides = 8;
    const unsigned int count = static_cast<unsigned int>((rings + 1) * sides);
    auto vertices = vsg::vec3Array::create(count);
    auto normals = vsg::vec3Array::create(count);
    auto indices = vsg::uintArray::create(rings * sides * 6);
    for (int i = 0; i <= rings; ++i) {
        const double z = end * i / rings;
        const auto p = center(z);
        const auto tangent = vsg::normalize(center(z + .01) - center(z - .01));
        const double angle = s == 6 ? 0 : 2 * pi * s / 6 + z * ropeRate;
        vsg::dvec3 axis(std::cos(angle), std::sin(angle), 0);
        if (std::abs(vsg::dot(axis, tangent)) > .95)
            axis = vsg::dvec3(-std::sin(angle), std::cos(angle), 0);
        const auto u = vsg::normalize(axis - tangent * vsg::dot(axis, tangent));
        const auto v = vsg::cross(tangent, u);
        for (int j = 0; j < sides; ++j) {
            const double a = 2 * pi * j / sides;
            const auto normal = u * std::cos(a) + v * std::sin(a);
            const auto point = p + normal * 10.0;
            const int k = i * sides + j;
            (*vertices)[k].set(static_cast<float>(point.x), static_cast<float>(point.y), static_cast<float>(point.z));
            (*normals)[k].set(static_cast<float>(normal.x), static_cast<float>(normal.y), static_cast<float>(normal.z));
            if (i < rings) {
                unsigned int a0 = k, b = i * sides + (j + 1) % sides;
                unsigned int c = b + sides, d = a0 + sides;
                int n = (i * sides + j) * 6;
                (*indices)[n] = a0; (*indices)[n+1] = b; (*indices)[n+2] = c;
                (*indices)[n+3] = a0; (*indices)[n+4] = c; (*indices)[n+5] = d;
            }
        }
    }
    const auto &c = model.color[s][w];
    auto colors = vsg::vec4Array::create(1);
    (*colors)[0].set(c[0], c[1], c[2], c[3]);
    auto draw = vsg::VertexIndexDraw::create();
    // Match the bindings configured for the shared pipeline below.
    vsg::DataList arrays{vertices, normals, colors};
    draw->assignArrays(arrays);
    draw->assignIndices(indices);
    draw->indexCount = rings * sides * 6;
    draw->instanceCount = 1;
    return draw;
}
}

SimpleRopePlugin::SimpleRopePlugin()
    : vvPlugin("SimpleRope")
{
}

SimpleRopePlugin::~SimpleRopePlugin()
{
    if (root && vv)
        vvPluginSupport::removeChild(vv->getObjectsRoot().get(), root.get());
}

bool SimpleRopePlugin::init()
{
    root = vsg::Group::create();
    rebuild();
    vv->getObjectsRoot()->addChild(root);
    vv->addedNode(root, this);
    createUI();
    return true;
}

void SimpleRopePlugin::rebuild()
{
    auto pipeline = vsg::GraphicsPipelineConfigurator::create(vsg::createPhongShaderSet());
    if (vv->options)
        pipeline->assignInheritedState(vv->options->inheritedState);

    pipeline->enableArray("vsg_Vertex", VK_VERTEX_INPUT_RATE_VERTEX, sizeof(vsg::vec3), VK_FORMAT_R32G32B32_SFLOAT);
    pipeline->enableArray("vsg_Normal", VK_VERTEX_INPUT_RATE_VERTEX, sizeof(vsg::vec3), VK_FORMAT_R32G32B32_SFLOAT);
    pipeline->enableArray("vsg_Color", VK_VERTEX_INPUT_RATE_INSTANCE, sizeof(vsg::vec4), VK_FORMAT_R32G32B32A32_SFLOAT);

    auto material = vsg::PhongMaterialValue::create();
    material->value().diffuse = vsg::vec4(1, 1, 1, 1);
    material->value().specular = vsg::vec4(.15f, .15f, .15f, 1);
    material->value().shininess = 24.0f;
    pipeline->assignDescriptor("material", material);
    pipeline->init();
    auto state = vsg::StateGroup::create();
    pipeline->copyTo(state, vv->options ? vv->options->sharedObjects : vsg::ref_ptr<vsg::SharedObjects>{});
    for (int s = 0; s < RopeModel::strands; ++s)
        for (int w = 0; w < RopeModel::wires; ++w)
            if (auto mesh = makeWire(model, s, w))
                state->addChild(mesh);

    // Compile replacement buffers before exposing them to the render graph.
    vsg::ref_ptr<vsg::Node> node = state;
    vvViewer::instance()->compileNode(node);
    root->children.clear();
    root->addChild(node);
}

int SimpleRopePlugin::selectedStrand() const
{
    return strand ? std::max(0, std::min(6, strand->selectedIndex())) : 0;
}

int SimpleRopePlugin::selectedWire() const
{
    return wire ? std::max(0, std::min(7, wire->selectedIndex())) : 0;
}

void SimpleRopePlugin::updateSelection()
{
    int s = selectedStrand(), w = selectedWire();
    if (factor) factor->setValue(w == 7 ? model.strandLength[s] : model.wireLength[s][w]);
    if (w == 7) w = 6;
    const auto &c = model.color[s][w];
    if (red) red->setValue(c[0]);
    if (green) green->setValue(c[1]);
    if (blue) blue->setValue(c[2]);
}

void SimpleRopePlugin::preset(int mode)
{
    model.reset();
    if (mode == 1) {
        for (int s = 0; s < 6; ++s) model.wireLength[s].fill(.5f);
    } else if (mode >= 2) {
        model.strandLength.fill(0);
        model.strandLength[0] = 1;
        if (mode == 2) model.strandLength[6] = 1;
        if (mode >= 4) {
            model.wireLength[0].fill(0);
            model.wireLength[0][0] = 1;
            model.strandLength[6] = mode == 5 ? 1.f : 0.f;
            if (mode == 5) model.wireLength[0][6] = 1;
        }
    }
    strandPitch->setValue(model.strandTwist);
    ropePitch->setValue(model.ropeTwist);
    length->setValue(model.length);
    updateSelection();
    rebuild();
}

void SimpleRopePlugin::createUI()
{
    uiOwner.reset(new ui::Owner("SimpleRope", vv->ui));
    auto menu = new ui::Menu("Rope", uiOwner.get());
    auto basic = new ui::Group(menu, "Basic");
    basic->setText("Basic settings");
    auto slider = [](ui::Group *group, const char *name, const char *label,
                     double min, double max, double value) {
        auto item = new ui::Slider(group, name);
        item->setText(label);
        item->setBounds(min, max);
        item->setValue(value);
        return item;
    };
    strandPitch = slider(basic, "StrandPitch", "Strand twist length", 2, 1000, model.strandTwist);
    ropePitch = slider(basic, "RopePitch", "Rope twist length", 2, 1000, model.ropeTwist);
    length = slider(basic, "Length", "Rope length", 100, 5000, model.length);
    strandPitch->setCallback([this](double v, bool done) {
        if (done) { model.strandTwist = static_cast<float>(model.strandTwist < 0 ? -v : v); rebuild(); }
    });
    ropePitch->setCallback([this](double v, bool done) {
        if (done) { model.ropeTwist = static_cast<float>(model.ropeTwist < 0 ? -v : v); rebuild(); }
    });
    length->setCallback([this](double v, bool done) {
        if (done) { model.length = static_cast<float>(v); rebuild(); }
    });
    strand = new ui::SelectionList(basic, "Strand");
    strand->setList({"Strand 1", "Strand 2", "Strand 3", "Strand 4", "Strand 5", "Strand 6", "Core"});
    strand->select(0);
    wire = new ui::SelectionList(basic, "Wire");
    wire->setList({"Wire 1", "Wire 2", "Wire 3", "Wire 4", "Wire 5", "Wire 6", "Core", "Whole strand"});
    wire->select(0);
    strand->setCallback([this](int) { updateSelection(); });
    wire->setCallback([this](int) { updateSelection(); });
    factor = slider(basic, "LengthFactor", "Length factor", 0, 1.3, 1);
    factor->setCallback([this](double v, bool done) {
        if (!done) return;
        int s = selectedStrand(), w = selectedWire();
        if (w == 7) model.strandLength[s] = static_cast<float>(v);
        else model.wireLength[s][w] = static_cast<float>(v);
        rebuild();
    });
    auto colors = new ui::Group(menu, "Colors");
    colors->setText("Color");
    red = slider(colors, "Red", "Red", 0, 1, .9);
    green = slider(colors, "Green", "Green", 0, 1, .9);
    blue = slider(colors, "Blue", "Blue", 0, 1, .9);
    auto apply = [this](bool all) {
        RopeModel::Color c{{static_cast<float>(red->value()), static_cast<float>(green->value()),
                            static_cast<float>(blue->value()), 1}};
        int s = selectedStrand(), w = selectedWire();
        if (all) for (auto &row : model.color) row.fill(c);
        else if (w == 7) model.color[s].fill(c);
        else model.color[s][w] = c;
        rebuild();
    };
    auto colorRope = new ui::Action(colors, "RopeColor");
    colorRope->setText("Apply to rope");
    colorRope->setCallback([apply]() { apply(true); });
    auto colorWire = new ui::Action(colors, "WireColor");
    colorWire->setText("Apply to selection");
    colorWire->setCallback([apply]() { apply(false); });

    auto presets = new ui::Group(menu, "Presets");
    const char *names[] = {"Origin", "50% strands", "Core and strand", "Strand", "Wire", "Core and wire"};
    for (int i = 0; i < 6; ++i) {
        auto action = new ui::Action(presets, "Preset" + std::to_string(i));
        action->setText(names[i]);
        action->setCallback([this, i]() { preset(i); });
    }
    auto twist = new ui::Group(menu, "Twist");
    const char *twists[] = {"Parallel left", "Parallel right", "Crossed left", "Crossed right"};
    for (int i = 0; i < 4; ++i) {
        auto action = new ui::Action(twist, "Twist" + std::to_string(i));
        action->setText(twists[i]);
        action->setCallback([this, i]() {
            model.strandTwist = (i == 0 || i == 3) ? -std::abs(model.strandTwist) : std::abs(model.strandTwist);
            model.ropeTwist = i < 2 ? std::abs(model.ropeTwist) : -std::abs(model.ropeTwist);
            rebuild();
        });
    }
    auto files = new ui::Group(menu, "Files");
    auto open = new ui::FileBrowser(files, "Load");
    open->setText("Load rope");
    open->setCallback([this](const std::string &file) {
        if (!model.load(file)) { std::fprintf(stderr, "SimpleRope: cannot load %s\n", file.c_str()); return; }
        strandPitch->setValue(std::abs(model.strandTwist));
        ropePitch->setValue(std::abs(model.ropeTwist));
        length->setValue(model.length);
        updateSelection();
        rebuild();
    });
    auto save = new ui::FileBrowser(files, "Save", true);
    save->setText("Save rope");
    save->setCallback([this](const std::string &file) {
        if (!model.save(file)) std::fprintf(stderr, "SimpleRope: cannot save %s\n", file.c_str());
    });
    updateSelection();
}
}

VIVEPLUGIN(vive::SimpleRopePlugin)
