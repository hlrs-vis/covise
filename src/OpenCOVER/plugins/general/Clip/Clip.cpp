#include "Clip.h"

#include <cover/coVRPluginSupport.h>
#include <cover/coVRConfig.h>
#include <cover/coVRFileManager.h>

#include <osg/Geode>
#include <osg/Geometry>
#include <osg/MatrixTransform>
#include <osg/NodeVisitor>
#include <osg/Material>
#include <osg/Texture>
#include <osg/ShapeDrawable>
#include <osg/Program>
#include <osg/Shader>
#include <osg/Uniform>
#include <osg/StateSet>
#include <osg/StateAttribute>
#include <osg/Depth>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <cover/coVRPluginList.h>

#include "ClipBoxNode.h"
#include "ClipShared.h"
#include "ClipUIManager.h"
#include "utils.h"

using namespace opencover;
using namespace clip;
using namespace clip::visitor;
using namespace clip::shader;

namespace
{
// unique box node name from a single running counter
static std::string nextBoxName()
{
    static int counter = 0;
    return CLIP_BOX_PREFIX + std::to_string(counter++);
}
}

// ---------------------------------------------------------------------------
// plugin implementation
// ---------------------------------------------------------------------------
ClipPlugin::ClipPlugin()
    : coVRPlugin(COVER_PLUGIN_NAME)
    , ui::Owner("Clip", cover->ui)
{
}

ClipPlugin::~ClipPlugin()
{
    coVRSelectionManager::instance()->removeListener(this);
}

bool ClipPlugin::init()
{
    std::fprintf(stderr, "CLIP: plugin loaded (v2: shader box cutting)\n");
    coVRSelectionManager::instance()->addListener(this);

    // config bindings first: initUI() reads the configured values
    m_cfgTargets = configStringArray("Setup", "targets", {}, config::Flag::PerModel);
    m_cfgTargets->setUpdater([this]()
        { loadSetup(); });
    // boxes are defined as "minX,minY,minZ,maxX,maxY,maxZ" strings; they need
    // no source object in the scene
    m_cfgBoxes = configStringArray("Setup", "boxes", {}, config::Flag::PerModel);
    m_cfgBoxes->setUpdater([this]()
        { loadSetup(); });
    m_cfgShowBoxes = configBool("Setup", "showBoxes", true, config::Flag::PerModel);
    m_showBoxes = m_cfgShowBoxes->value();
    m_cfgShowBoxes->setUpdater([this](const bool &v)
        { setBoxesVisible(v); });

    initUI();
    loadSetup();

    return true;
}

void ClipPlugin::initUI()
{
    // all UI logic lives in ClipUIManager; it only reports user actions
    // back here through these callbacks (and the box size slider drag)
    auto cbs = ClipUIManager::Callbacks(
        [this](ClipMode m, bool on)
        {
            // the mode buttons auto-toggle on press; activate on toggle-on,
            // and on toggle-off drop back to none only when it was this mode
            if (on || m_mode == m)
                setMode(on ? m : ClipMode::None);
        },
        [this](bool) { removeLastBox(); },
        [this](bool) { clearAll(); },
        [this](bool) { loadSetup(); },
        [this](bool) { saveSetup(); },
        [this](bool visible) { setBoxesVisible(visible); },
        [this](ClipBoxNode *, const osg::Vec3 &size) { boxSizeDrag(size); });
    m_ui = std::make_unique<ClipUIManager>(std::move(cbs));
    m_ui->setBoxesVisible(m_showBoxes);
    updateUi();
}

bool ClipPlugin::destroy()
{
    clearAll();
    coVRSelectionManager::instance()->removeListener(this);
    // leave Selection mode if we still are in one of our pick modes (a
    // leftover pick mode would keep stealing clicks from the other plugins)
    if (m_mode != ClipMode::None)
        setMode(ClipMode::None);
    m_ui.reset(); // destroy the UI elements before the plugin (their owner) goes
    return true;
}

// ---------------------------------------------------------------------------
// scene-graph helpers
// ---------------------------------------------------------------------------

osg::Node *ClipPlugin::topObjectOf(osg::Node *node) const
{
    if (!node)
        return nullptr;
    osg::Group *root = cover->getObjectsRoot();
    if (!root)
        return nullptr;

    std::vector<osg::Node *> chain;
    osg::Node *n = node;
    while (n)
    {
        if (n->getName().find(CLIP_BOX_PREFIX) == 0)
            return nullptr; // never clip our own boxes
        chain.push_back(n);
        if (n->getNumParents() == 1 && n->getParent(0) == root)
            break;
        if (n->getNumParents() == 0)
            return nullptr;
        n = n->getParent(0);
    }
    if (chain.empty() || !(chain.back()->getNumParents() == 1 && chain.back()->getParent(0) == root))
        return nullptr;

    for (size_t j = chain.size(); j-- > 0;)
        if (!coVRSelectionManager::instance()->isHelperNode(chain[j]))
            return chain[j];
    return chain.back();
}

osg::Node *ClipPlugin::innerObjectOf(osg::Node *child) const
{
    if (!child)
        return nullptr;
    osg::Node *n = child;
    osg::Group *g = n->asGroup();
    while (g && coVRSelectionManager::instance()->isHelperNode(n) && g->getNumChildren() > 0)
    {
        n = g->getChild(0);
        g = n->asGroup();
    }
    return n;
}

bool ClipPlugin::matchName(const std::string &cfgName, const std::string &nodeName)
{
    if (cfgName.empty() || nodeName.empty())
        return false;
    if (cfgName == nodeName)
        return true;

    // file-loaded objects are named by their (url) path: "terrain" or
    // "terrain.obj" should match "/some/path/terrain.obj"
    const std::string base = cfgName.substr(cfgName.find_last_of("/\\") + 1);
    if (base == nodeName)
        return true;
    if (base.size() > 4 && base.size() <= nodeName.size() &&
        nodeName.compare(nodeName.size() - base.size(), base.size(), base) == 0)
        return true;

    // allow a plain prefix as well ("build" -> "building1.obj")
    return cfgName.size() >= 3 && nodeName.find(cfgName) == 0;
}

osg::Node *ClipPlugin::topNodeOf(const std::string &name) const
{
    if (name.empty())
        return nullptr;

    osg::Group *root = cover->getObjectsRoot();
    if (!root)
        return nullptr;

    osg::Node *top = nullptr;
    for (unsigned int i = 0; i < root->getNumChildren(); ++i)
    {
        osg::Node *child = root->getChild(i);
        if (!child)
            continue;
        // a moved object sits INSIDE a helper that is the direct child of the
        // root: match (and return) the object inside it, not the helper
        osg::Node *inner = innerObjectOf(child);
        if (!inner || inner->getName().find(CLIP_BOX_PREFIX) == 0)
            continue;
        const std::string n = inner->getName();
        if (n == name)
        {
            top = inner;
            break;
        }
        if (!top && matchName(name, n))
            top = inner;
    }
    return top;
}

osg::Geode *ClipPlugin::findGeodeForName(const std::string &name) const
{
    if (name.empty())
        return nullptr;

    // 1) a top-level object carrying the name (helper-aware)
    osg::Node *top = topNodeOf(name);
    if (top)
    {
        if (top->asGeode())
            return top->asGeode();
        std::vector<osg::Geode *> list;
        GeodeAllVisitor v2(list);
        top->accept(v2);
        if (!list.empty())
            return list.front();
    }

    // 2) a named sub-node (a geode/group named after an OBJ material group,
    //    a photogrammetry tile, ...) inside any top-level object
    osg::Group *root = cover->getObjectsRoot();
    if (!root)
        return nullptr;
    for (unsigned int i = 0; i < root->getNumChildren(); ++i)
    {
        osg::Node *child = root->getChild(i);
        if (!child || child->getName().find(CLIP_BOX_PREFIX) == 0)
            continue;
        NameSearchVisitor v(name);
        child->accept(v);
        if (!v.node)
            continue;
        if (v.node->asGeode())
            return v.node->asGeode();
        std::vector<osg::Geode *> list;
        GeodeAllVisitor gv(list);
        v.node->accept(gv);
        if (!list.empty())
            return list.front();
    }
    return nullptr;
}

std::string ClipPlugin::displayNameOf(osg::Node *node) const
{
    osg::Node *top = topObjectOf(node);
    if (node && node != top && !node->getName().empty())
        return node->getName();
    return top ? top->getName() : "";
}

// the node that is actually clipped for a target name: the top-level object
// when the name matches it, or the named sub-node carrying the name
osg::Node *ClipPlugin::findClipNode(const std::string &name) const
{
    osg::Node *top = topNodeOf(name);
    if (!top)
        return nullptr;
    if (top->getName() == name)
        return top;
    NameSearchVisitor v(name);
    top->accept(v);
    return v.node;
}

void ClipPlugin::geodeWorldAABB(const osg::Geode *geode, osg::Vec3 &min, osg::Vec3 &max)
{
    min.set(FLT_MAX, FLT_MAX, FLT_MAX);
    max.set(-FLT_MAX, -FLT_MAX, -FLT_MAX);
    if (!geode)
        return;

    osg::Group *root = cover->getObjectsRoot();
    for (unsigned int i = 0; i < geode->getNumDrawables(); ++i)
    {
        const osg::BoundingSphere bs = geode->getDrawable(i)->getBound();
        const osg::Vec3 c = bs.center();
        const float r = bs.radius();
        osg::NodePathList paths = geode->getParentalNodePaths(root);
        if (paths.empty())
            continue;
        const osg::Matrix m = localToWorldBelowRoot(paths.front());
        for (int a = 0; a < 8; ++a)
        {
            osg::Vec3 corner(c.x() + ((a & 1) ? r : -r), c.y() + ((a & 2) ? r : -r), c.z() + ((a & 4) ? r : -r));
            // `corner * m` (preMult), NOT `m * corner` -- see worldAABB: the
            // column-vector product with perspective divide would warp the
            // bound for any geode whose chain carries a translation.
            corner = corner * m;
            min = osg::Vec3(std::min(min.x(), corner.x()), std::min(min.y(), corner.y()), std::min(min.z(), corner.z()));
            max = osg::Vec3(std::max(max.x(), corner.x()), std::max(max.y(), corner.y()), std::max(max.z(), corner.z()));
        }
    }
    if (min.x() > max.x() || min.y() > max.y() || min.z() > max.z())
        min = max = osg::Vec3(0.0f, 0.0f, 0.0f); // empty geode: fall back to the origin
}


void ClipPlugin::setMode(ClipMode m)
{
    if (m_mode == m)
        return;
    const bool wasActive = (m_mode != ClipMode::None);
    const bool becomesActive = (m != ClipMode::None);

    // entering a pick mode: the user is about to click on objects, so switch
    // the navigation into Selection mode automatically (remember where we
    // came from); leaving a pick mode restores it. Only restored while the
    // navigation is still in Selection: if the user switched manually in
    // the meantime (or a provider mode was unloaded), that choice wins.
    if (becomesActive && !wasActive)
    {
        m_savedNavMode = coVRNavigationManager::instance()->getMode();
        coVRNavigationManager::instance()->setNavMode(coVRNavigationManager::Select);
    }
    else if (wasActive && !becomesActive &&
             coVRNavigationManager::instance()->getMode() == coVRNavigationManager::Select)
    {
        // restoring the previous mode; built-in modes are always restorable.
        // A provider-based mode (ID >= NumNavModes, e.g. the Move plugin's)
        // might be gone by now - in that case keep Selection: the user can
        // pick their navigation mode again in the menu
        if (m_savedNavMode >= 0 && m_savedNavMode < coVRNavigationManager::NumNavModes)
            coVRNavigationManager::instance()->setNavMode(m_savedNavMode);
    }

    m_mode = m;
    m_ui->setMode(m);
}

// ---------------------------------------------------------------------------
// clip shader injection
// ---------------------------------------------------------------------------

bool ClipPlugin::geodeHasVertexColor(const osg::Geode *geode)
{
    for (unsigned int i = 0; i < geode->getNumDrawables(); ++i)
    {
        auto *geom = geode->getDrawable(i)->asGeometry();
        if (geom && geom->getColorArray())
            return true;
    }
    return false;
}

osg::Texture *ClipPlugin::geodeTexture(osg::Geode *geode, int &unit)
{
    // the outline shader's pattern: the texture sits on unit 0 of one of the
    // drawables' (or the geode's) state sets
    for (int searchUnit = 0; searchUnit < 8; ++searchUnit)
    {
        osg::StateSet *ss = geode->getStateSet();
        osg::Texture *t = ss ? dynamic_cast<osg::Texture *>(ss->getTextureAttribute(searchUnit, osg::StateAttribute::TEXTURE)) : nullptr;
        if (t)
        {
            unit = searchUnit;
            return t;
        }
        for (unsigned int i = 0; i < geode->getNumDrawables(); ++i)
        {
            ss = geode->getDrawable(i)->getStateSet();
            t = ss ? dynamic_cast<osg::Texture *>(ss->getTextureAttribute(searchUnit, osg::StateAttribute::TEXTURE)) : nullptr;
            if (t)
            {
                unit = searchUnit;
                return t;
            }
        }
    }
    return nullptr;
}

void ClipPlugin::applyClipToGeode(osg::Geode *geode)
{
    if (!geode || m_geodeClip.count(geode))
        return;

    // one shared program instance, attached to every clipped geode
    if (!m_program)
    {
        m_program = new osg::Program();
        auto vs = loadClipShader("clip.vert", osg::Shader::VERTEX);
        auto fs = loadClipShader("clip.frag", osg::Shader::FRAGMENT);
        
        m_program->addShader(vs);
        m_program->addShader(fs);

        // the shared, per-frame uniforms (same instance on all geodes)
        m_boxMin = new osg::Uniform(osg::Uniform::FLOAT_VEC3, "clipBoxMin", 16);
        m_boxMax = new osg::Uniform(osg::Uniform::FLOAT_VEC3, "clipBoxMax", 16);
        m_boxCount = new osg::Uniform(osg::Uniform::INT, "clipBoxCount", 1);
        m_boxCount->setElement(0, 0);
    }

    GeodeClipSave save;

    // sample the geode's appearance BEFORE touching its state
    osg::StateSet *ss = geode->getStateSet();
    // the texture search must run even when the geode has NO state set: many
    // exporters (e.g. osg2/photogrammetry pipelines like Winterhalde_OSG.osgb)
    // put the texture only on the drawables' state sets. Skipping it here used
    // to latch clipHasTexture=0 for such tiles -> the shader output pure white
    // (unlit, no texture, no vertex colors).
    save.texUnit = 0;
    save.texture = geodeTexture(geode, save.texUnit);
    if (ss)
    {
        save.hadTextureAttribute = ss->getTextureAttribute(save.texUnit, osg::StateAttribute::TEXTURE) != nullptr;
        save.depth = dynamic_cast<osg::Depth *>(ss->getAttribute(osg::StateAttribute::DEPTH));
        save.hadDepth = ss->getMode(GL_DEPTH_TEST) == osg::StateAttribute::ON;
    }
    save.vertexColor = geodeHasVertexColor(geode);

    ss = geode->getOrCreateStateSet();

    // everything the shader replaces is switched off; the original material /
    // texture / depth are saved above for an exact restore
    {
        auto *mat = dynamic_cast<osg::Material *>(ss->getAttribute(osg::StateAttribute::MATERIAL));
        if (mat)
        {
            save.material = mat;
            ss->removeAttribute(osg::StateAttribute::MATERIAL);
        }
    }
    if (save.hadTextureAttribute)
    {
        save.texture = dynamic_cast<osg::Texture *>(ss->getTextureAttribute(save.texUnit, osg::StateAttribute::TEXTURE));
        ss->removeTextureAttribute(save.texUnit, osg::StateAttribute::TEXTURE);
    }
    if (save.hadDepth)
    {
        save.depth = dynamic_cast<osg::Depth *>(ss->getAttribute(osg::StateAttribute::DEPTH));
        ss->removeMode(GL_DEPTH_TEST);
    }

    // rebind the original texture onto the geode's own state set, where the
    // shader can see it (drawable-level textures are not visible from a
    // geode-level shader)
    if (save.texture)
        ss->setTextureAttributeAndModes(save.texUnit, save.texture, osg::StateAttribute::ON);

    // per-geode uniforms
    // NOTE: must be FLOAT_MAT4 (osg::Matrixf) - the shader declares `uniform mat4`
    // (float). An osg::Matrix (Matrixd) uniform would be applied via
    // glUniformMatrix4dv and fail with GL_INVALID_OPERATION on a float mat4.
    save.worldMatrix = new osg::Uniform("clipWorldMatrix", osg::Matrixf());
    save.hasTexture = new osg::Uniform("clipHasTexture", save.texture ? 1 : 0);
    save.hasVertexColor = new osg::Uniform("clipHasVertexColor", save.vertexColor ? 1 : 0);
    if (save.texture)
        save.texUnitUniform = new osg::Uniform("clipBaseTexture", save.texUnit);

    // attach: shared program + shared + per-geode uniforms
    ss->setAttributeAndModes(m_program.get(), osg::StateAttribute::ON);
    ss->addUniform(m_boxMin.get());
    ss->addUniform(m_boxMax.get());
    ss->addUniform(m_boxCount.get());
    ss->addUniform(save.worldMatrix.get());
    ss->addUniform(save.hasTexture.get());
    ss->addUniform(save.hasVertexColor.get());
    if (save.texUnitUniform)
        ss->addUniform(save.texUnitUniform.get());

    m_geodeClip[geode] = save;

}

void ClipPlugin::removeClipFromGeode(osg::Geode *geode)
{
    auto it = m_geodeClip.find(geode);
    if (it == m_geodeClip.end())
        return;
    GeodeClipSave save = it->second;
    m_geodeClip.erase(it);

    osg::StateSet *ss = geode->getOrCreateStateSet();
    ss->removeAttribute(osg::StateAttribute::PROGRAM);
    // remove the geode-level texture binding we added for the shader (the
    // original drawable-level binding, if any, is left untouched)
    if (save.texture)
        ss->removeTextureAttribute(save.texUnit, osg::StateAttribute::TEXTURE);

    // restore what we saved
    if (save.material)
        ss->setAttributeAndModes(save.material, osg::StateAttribute::ON);
    if (save.hadTextureAttribute && save.texture)
        ss->setTextureAttributeAndModes(save.texUnit, save.texture, osg::StateAttribute::ON);
    if (save.hadDepth)
    {
        ss->setMode(GL_DEPTH_TEST, osg::StateAttribute::ON);
        if (save.depth)
            ss->setAttributeAndModes(save.depth, osg::StateAttribute::ON);
    }
}

// ---------------------------------------------------------------------------
// targets
// ---------------------------------------------------------------------------

void ClipPlugin::addTarget(const std::string &name, bool interactive)
{
    if (interactive && !name.empty())
        m_interactiveTarget = name;
    if (name.empty() || m_targetIndex.count(name))
        return;

    // the node that is actually clipped: the top-level object itself when the
    // name matches it, or a named sub-node (a photogrammetry tile, an OBJ
    // material group) when the name points inside an object
    osg::Node *top = topNodeOf(name);
    osg::Node *clip = top;
    if (!top || top->getName() != name)
    {
        osg::Geode *geode = findGeodeForName(name);
        if (!geode)
        {
            m_ui->setStatusLabel("No such object: " + name);
            return;
        }
        top = topObjectOf(geode);
        if (!top)
        {
            return;
        }
        clip = geode;
    }

    Target t;
    t.name = name;
    t.topNode = top;
    t.clipNode = clip;
    {
        GeodeAllVisitor gv(t.geodes);
        clip->accept(gv);
    }
    if (t.geodes.empty())
    {
        m_ui->setStatusLabel("No geodes in: " + name);
        return;
    }

    size_t index = m_targets.size();
    m_targets.push_back(t);
    m_targetIndex[name] = index;

    // apply the clip shader to all (currently loaded) geodes
    for (osg::Geode *g : m_targets.back().geodes)
        applyClipToGeode(g);

    m_manual = true;
    updateUi();
    if (cover->debugLevel(3))
        std::fprintf(stderr, "CLIP: target = %s (%zu geodes)\n", name.c_str(), m_targets.back().geodes.size());
}

void ClipPlugin::removeTarget(const std::string &name)
{
    auto it = m_targetIndex.find(name);
    if (it == m_targetIndex.end())
        return;

    Target &t = m_targets[it->second];
    for (osg::Geode *g : t.geodes)
        removeClipFromGeode(g);
    m_targets.erase(m_targets.begin() + it->second);
    m_targetIndex.erase(it);
    if (m_interactiveTarget == name)
        m_interactiveTarget.clear();

    // renumber the index map
    for (size_t i = 0; i < m_targets.size(); ++i)
        m_targetIndex[m_targets[i].name] = i;

    m_manual = true;
    updateUi();
    if (cover->debugLevel(3))
        std::fprintf(stderr, "CLIP: removed target = %s\n", name.c_str());
}

// keep one target's geode list in sync with the live scene (paged tiles are
// added/expired by the DatabasePager while the plugin runs). Returns true if
// anything changed.
bool ClipPlugin::reconcileTargetGeodes(Target &target)
{
    // re-resolve the nodes: the cached ones may have been wrapped by the Move
    // plugin or replaced on reload
    osg::Node *top = target.topNode.get();
    osg::Node *liveTop = top ? topObjectOf(top) : nullptr;
    if (liveTop)
        target.topNode = liveTop;
    else
        top = target.topNode = topNodeOf(target.name);
    if (!top)
        return false;

    osg::Node *clip = target.clipNode.get();
    // the cached clip node must still belong to the same top-level object
    if (!clip || topObjectOf(clip) != top)
        clip = target.clipNode = (target.topNode->getName() == target.name) ? target.topNode.get() : findClipNode(target.name);
    if (!clip)
        return false;

    std::vector<osg::Geode *> liveGeodes;
    GeodeAllVisitor gv(liveGeodes);
    clip->accept(gv);

    // apply the clip to new geodes
    for (osg::Geode *g : liveGeodes)
    {
        if (!m_geodeClip.count(g))
        {
            applyClipToGeode(g);
            target.geodes.push_back(g);
        }
    }
    // restore geodes that are gone (expired pages, removed drawables)
    for (size_t i = target.geodes.size(); i-- > 0;)
    {
        bool alive = std::find(liveGeodes.begin(), liveGeodes.end(), target.geodes[i]) != liveGeodes.end();
        if (!alive)
        {
            removeClipFromGeode(target.geodes[i]);
            target.geodes.erase(target.geodes.begin() + i);
        }
    }
    return liveGeodes.size() != target.geodes.size();
}

void ClipPlugin::reconcileTargets()
{
    for (Target &t : m_targets)
        reconcileTargetGeodes(t);
}

// ---------------------------------------------------------------------------
// boxes
// ---------------------------------------------------------------------------

void ClipPlugin::boxFromObject(osg::Geode *geode, const std::string &name)
{
    if (!geode)
        return;

    osg::Vec3 min, max;
    geodeWorldAABB(geode, min, max);
    addBoxAABB(min, max);
    if (cover->debugLevel(3))
        std::fprintf(stderr, "CLIP: box from object %s: min=(%g,%g,%g) max=(%g,%g,%g)\n", name.c_str(), min.x(), min.y(), min.z(), max.x(), max.y(), max.z());
}

void ClipPlugin::addBoxAABB(const osg::Vec3 &min, const osg::Vec3 &max)
{
    osg::Group *root = cover->getObjectsRoot();
    if (!root)
        return;
    // guard against degenerate / inverted boxes, and against non-finite
    // coordinates (a geode bound can be infinite while tiles are still
    // loading); such a box would persist as an "edge into infinity"
    if (!std::isfinite(min.x()) || !std::isfinite(min.y()) || !std::isfinite(min.z()) ||
        !std::isfinite(max.x()) || !std::isfinite(max.y()) || !std::isfinite(max.z()))
    {
        if (cover->debugLevel(3))
            std::fprintf(stderr, "CLIP: ignoring box with non-finite bounds\n");
        return;
    }
    osg::Vec3 lo(std::min(min.x(), max.x()), std::min(min.y(), max.y()), std::min(min.z(), max.z()));
    osg::Vec3 hi(std::max(min.x(), max.x()), std::max(min.y(), max.y()), std::max(min.z(), max.z()));
    if ((hi - lo).length2() <= 0.0f)
        return;

    auto box = new ClipBoxNode(nextBoxName());
    box->setAABB(lo, hi);
    root->addChild(box);

    m_boxes.push_back(box);
    m_manual = true;
    updateUi();
    updateBoxSizeUi();
    if (cover->debugLevel(3))
        std::fprintf(stderr, "CLIP: box %s: min=(%g,%g,%g) max=(%g,%g,%g)\n", box->getName().c_str(), lo.x(), lo.y(), lo.z(), hi.x(), hi.y(), hi.z());
}

void ClipPlugin::addBoxAt(const osg::Vec3 &point)
{
    const osg::Vec3 size(clip::DEFAULT_BOX_SIZE[0], clip::DEFAULT_BOX_SIZE[1], clip::DEFAULT_BOX_SIZE[2]);
    // bottom-anchored: the point is the box's lower corner
    addBoxAABB(point, point + size);
}

void ClipPlugin::removeLastBox()
{
    if (m_boxes.empty())
        return;
    auto box = m_boxes.back();
    if (box->getNumParents() > 0)
        box->getParent(0)->removeChild(box.get());
    m_boxes.pop_back();
    m_manual = true;
    updateUi();
    updateBoxSizeUi();
}

ClipBoxNode *ClipPlugin::selectedBox() const
{
    // the Selection manager stores two lists: the selected parents (the
    // top-level scene object the pick belongs to) and the intersected leaf
    // nodes (e.g. a geode of the box's ghost cube). topObjectOf() refuses
    // to return clip boxes, so resolve the box directly instead.
    // parent list: the top-level object of the selection IS the box
    auto parents = coVRSelectionManager::instance()->getSelectedParentList();
    for (auto it = parents.rbegin(); it != parents.rend(); ++it)
    {
        osg::Group *g = *it;
        if (auto *b = dynamic_cast<ClipBoxNode *>(g))
            return b;
    }
    // leaf list: walk up from the intersected node to the enclosing box
    auto nodes = coVRSelectionManager::instance()->getSelectionList();
    for (auto it = nodes.rbegin(); it != nodes.rend(); ++it)
    {
        for (osg::Node *n = *it; n; n = n->getNumParents() == 1 ? n->getParent(0) : nullptr)
        {
            if (auto *b = dynamic_cast<ClipBoxNode *>(n))
                return b;
        }
    }
    return nullptr;
}

void ClipPlugin::setBoxSize(ClipBoxNode *box, const osg::Vec3 &size)
{
    if (!box)
        return;
    osg::Group *root = cover->getObjectsRoot();
    osg::Vec3 lo, hi, c;
    if (root)
    {
        box->worldAABB(root, lo, hi);
        c = (lo + hi) * 0.5f;
    }
    else
    {
        osg::Matrix m = box->getMatrix();
        c = osg::Vec3(m(3, 0), m(3, 1), m(3, 2));
    }
    const osg::Vec3 s(std::max(size.x(), 1e-3f), std::max(size.y(), 1e-3f), std::max(size.z(), 1e-3f));
    box->setAABB(c - s * 0.5f, c + s * 0.5f);
    updateBoxSizeUi(box);
}

void ClipPlugin::updateBoxSizeUi(ClipBoxNode *box)
{
    // a null argument means "track whatever is currently selected"
    if (!box)
        box = selectedBox();
    if (!box)
    {
        // no box selected: park the sliders at the default box size
        m_ui->setBoxSizeSliders(osg::Vec3(clip::DEFAULT_BOX_SIZE[0], clip::DEFAULT_BOX_SIZE[1], clip::DEFAULT_BOX_SIZE[2]));
        return;
    }
    osg::Group *root = cover->getObjectsRoot();
    if (!root)
        return;
    // the extent of the box in world space (root space); that is what the
    // cut actually is, so the numbers stay correct while the box (or the
    // target) is being moved. Programmatic slider updates never fire the
    // slider callbacks, so refreshing here is side-effect free.
    osg::Vec3 lo, hi;
    box->worldAABB(root, lo, hi);
    m_ui->setBoxSizeSliders(hi - lo);
}

void ClipPlugin::boxSizeDrag(const osg::Vec3 &size)
{
    // the sliders were dragged: the argument is the full X/Y/Z triple read
    // from the sliders (ClipUIManager), so no per-axis state is needed here
    ClipBoxNode *box = selectedBox();
    if (!box)
    {
        // nothing selected yet: park the sliders back at the default size
        m_ui->setBoxSizeSliders(osg::Vec3(clip::DEFAULT_BOX_SIZE[0], clip::DEFAULT_BOX_SIZE[1], clip::DEFAULT_BOX_SIZE[2]));
        return;
    }
    setBoxSize(box, size);
    m_manual = true;
}

// the inverse of parseBoxString()
std::string ClipPlugin::boxString(const osg::Vec3 &lo, const osg::Vec3 &hi)
{
    // non-finite coordinates would serialize as literal "inf"/"nan" into the
    // config; callers are guarded, but never let it through here either
    if (!std::isfinite(lo.x()) || !std::isfinite(lo.y()) || !std::isfinite(lo.z()) ||
        !std::isfinite(hi.x()) || !std::isfinite(hi.y()) || !std::isfinite(hi.z()))
        return "";
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%.6g,%.6g,%.6g,%.6g,%.6g,%.6g",
                  (double)lo.x(), (double)lo.y(), (double)lo.z(),
                  (double)hi.x(), (double)hi.y(), (double)hi.z());
    return buf;
}

bool ClipPlugin::parseBoxString(const std::string &s, osg::Vec3 &lo, osg::Vec3 &hi)
{
    std::vector<double> v;
    v.reserve(6);
    char *end = nullptr;
    const char *p = s.c_str();
    while (*p)
    {
        while (*p == ',' || *p == ' ' || *p == '\t')
            ++p;
        if (!*p)
            break;
        const double d = std::strtod(p, &end);
        if (end == p)
            return false;
        v.push_back(d);
        p = end;
    }
    if (v.size() != 6)
        return false;
    lo = osg::Vec3(std::min(v[0], v[3]), std::min(v[1], v[4]), std::min(v[2], v[5]));
    hi = osg::Vec3(std::max(v[0], v[3]), std::max(v[1], v[4]), std::max(v[2], v[5]));
    // reject non-finite coordinates ("inf"/"nan" strings parse fine with
    // strtod); a box with an infinite corner renders as a normal box with
    // one top edge running into the distance and round-trips through the
    // config forever
    for (const auto val : { lo.x(), lo.y(), lo.z(), hi.x(), hi.y(), hi.z() })
        if (!std::isfinite(val))
            return false;
    return (hi - lo).length2() > 0.0;
}

void ClipPlugin::syncBoxes()
{
    if (!m_cfgBoxes)
        return;

    osg::Group *root = cover->getObjectsRoot();
    if (!root)
        return;

    // live box AABBs (root space), indexed by box pointer
    std::map<const ClipBoxNode *, std::pair<osg::Vec3, osg::Vec3> > live;
    for (const auto &b : m_boxes)
    {
        if (!b || b->getNumParents() == 0)
            continue;
        osg::Vec3 lo, hi;
        b->worldAABB(root, lo, hi);
        live[b.get()] = std::make_pair(lo, hi);
    }

    // 1) apply the configured boxes to the scene
    std::vector<ClipBoxNode *> applied;
    applied.reserve(live.size());
    std::set<std::string> appliedNames;
    for (const std::string &s : m_cfgBoxes->value())
    {
        osg::Vec3 lo, hi;
        if (!parseBoxString(s, lo, hi))
        {
            std::fprintf(stderr, "CLIP: ignoring invalid config box '%s'\n", s.c_str());
            continue;
        }
        // reuse a live box if one is close enough to be the same box
        ClipBoxNode *best = nullptr;
        float bestD = 0.25f; // ~0.5 world units per corner
        for (auto it = live.begin(); it != live.end(); ++it)
        {
            if (std::find(applied.begin(), applied.end(), it->first) != applied.end())
                continue;
            const osg::Vec3 cl = (it->second.first + it->second.second) * 0.5f;
            const osg::Vec3 ch = (lo + hi) * 0.5f;
            const float d = (cl - ch).length() * 0.5f;
            if (d < bestD)
            {
                best = const_cast<ClipBoxNode *>(it->first);
                bestD = d;
            }
        }
        if (best)
        {
            best->setAABB(lo, hi); // move/resize in place (preserves identity)
        }
        else
        {
            auto box = new ClipBoxNode(nextBoxName());
            box->setAABB(lo, hi);
            box->setNodeMask(m_showBoxes ? (Isect::Visible | Isect::Pick) : 0);
            root->addChild(box);
            m_boxes.push_back(box);
            best = box;
        }
        applied.push_back(best);
        appliedNames.insert(best->getName());
    }

    // 2) remove only the boxes that the config used to know about (matched
    //    them by name); boxes created manually are kept
    std::set<std::string> gone(m_cfgBoxApplied);
    for (const auto &n : appliedNames)
        gone.erase(n);
    for (const auto &n : gone)
    {
        for (auto bit = m_boxes.begin(); bit != m_boxes.end(); ++bit)
        {
            ClipBoxNode *b = *bit;
            if (b && b->getName() == n && b->getNumParents() > 0)
            {
                b->getParent(0)->removeChild(b);
                m_boxes.erase(bit);
                break;
            }
        }
    }

    m_cfgBoxApplied = appliedNames;
    updateUi();
}


void ClipPlugin::setBoxesVisible(bool visible)
{
    if (m_showBoxes == visible)
        return;
    m_showBoxes = visible;
    if (m_ui)
        m_ui->setBoxesVisible(visible);
    if (m_cfgShowBoxes)
        *m_cfgShowBoxes = visible;
    for (const auto &box : m_boxes)
        box->setNodeMask(visible ? (Isect::Visible | Isect::Pick) : 0);
}

void ClipPlugin::clearAll()
{
    // remove all boxes
    while (!m_boxes.empty())
    {
        auto box = m_boxes.back();
        if (box->getNumParents() > 0)
            box->getParent(0)->removeChild(box.get());
        m_boxes.pop_back();
    }
    // remove all targets (restores their geodes); copy the names first,
    // removeTarget() erases from m_targetIndex
    std::vector<std::string> names;
    names.reserve(m_targetIndex.size());
    for (const auto &kv : m_targetIndex)
        names.push_back(kv.first);
    for (const auto &n : names)
        removeTarget(n);
    m_interactiveTarget.clear();
    m_manual = false;
    m_ui->setBoxSizeSliders(osg::Vec3(clip::DEFAULT_BOX_SIZE[0], clip::DEFAULT_BOX_SIZE[1], clip::DEFAULT_BOX_SIZE[2]));
    updateUi();
}

// ---------------------------------------------------------------------------
// per-frame sync
// ---------------------------------------------------------------------------

void ClipPlugin::preFrame()
{
   // keep the box list in sync with the scene (boxes may have been removed
    // by the user / the Move plugin may have wrapped them) and re-resolve the
    // targets (a reload or a Move-plugin rewrap may have replaced the nodes).
    // Runs BEFORE the viewer frame, so it sees the scene as of the previous
    // frame; the paged tiles that the viewer loads DURING this frame are
    // picked up by postFrame().
    std::vector<std::string> boxNames;
    for (const auto &box : m_boxes)
        if (box && box->getNumParents() > 0)
            boxNames.push_back(box->getName());
    for (size_t i = m_boxes.size(); i-- > 0;)
    {
        if (!m_boxes[i] || m_boxes[i]->getNumParents() == 0)
            m_boxes.erase(m_boxes.begin() + i);
    }
    // newly added boxes (e.g. restored from a reload) are picked up by name
    {
        osg::Group *root = cover->getObjectsRoot();
    if (root)
    {
        for (unsigned int i = 0; i < root->getNumChildren(); ++i)
        {
            auto *inner = dynamic_cast<ClipBoxNode *>(innerObjectOf(root->getChild(i)));
            if (inner && std::find(boxNames.begin(), boxNames.end(), inner->getName()) == boxNames.end())
            {
                m_boxes.push_back(inner);
                boxNames.push_back(inner->getName());
            }
        }
    }
    }

    // keep the box ghosts' visibility in sync (a reload may re-create them)
    for (const auto &box : m_boxes)
    {
        unsigned int mask = box->getNodeMask();
        bool visible = (mask & Isect::Visible) != 0;
        if (visible != m_showBoxes)
            box->setNodeMask(m_showBoxes ? (Isect::Visible | Isect::Pick) : 0);
    }

    // keep the box size sliders in sync while the tracked box moves
    if (ClipBoxNode *selBox = selectedBox())
        if (selBox->getNumParents() > 0)
            updateBoxSizeUi(selBox);

    // keep the geode lists of paged targets in sync, then push the uniforms
    reconcileTargets();
    syncClipUniforms();
}

// Reconcile AFTER the viewer has rendered this frame. A PagedLOD tile
// requested during the cull pass of frame N is read asynchronously by the
// DatabasePager and merged into the scene graph in the update pass of the
// NEXT frame (updateTraversal -> addLoadedDataToSceneGraph). The preFrame()
// reconcile runs BEFORE that update pass, so a tile that just got merged is
// still missing from the clip lists for the frame it first renders in -
// a one-frame flash of un-clipped geometry when zooming. Reconciling here
// (after the render of the frame the tile first appeared in) applies the
// clip before it renders a second time, so the flash is at most one frame
// and usually not visible at all at 60 fps.
//
// The preFrame() reconcile stays: it also catches non-pager changes (plugin
// adds, Move-plugin rewraps, scene reloads) and removes the clip from
// expired pages.
void ClipPlugin::postFrame()
{
    if (m_targets.empty())
        return;

    reconcileTargets();
    syncClipUniforms();
}

void ClipPlugin::syncClipUniforms()
{
    if (m_geodeClip.empty())
        return;

    osg::Group *root = cover->getObjectsRoot();
    if (!root)
        return;


    // ---- shared uniforms: the box AABBs (root space) + the scene light ----
    int n = 0;
    for (const auto &box : m_boxes)
    {
        if (n >= CLIP_MAX_BOXES)
            break;
        osg::Vec3 min, max;
        box->worldAABB(root, min, max);
        m_boxMin->setElement(n, min);
        m_boxMax->setElement(n, max);
        ++n;
    }
    if (n < CLIP_MAX_BOXES)
    {
        // pad with a degenerate box that never cuts
        osg::Vec3 none(0.0f, 0.0f, 0.0f);
        for (int i = n; i < CLIP_MAX_BOXES; ++i)
        {
            m_boxMin->setElement(i, none);
            m_boxMax->setElement(i, none);
        }
    }
    m_boxCount->setElement(0, n);

    // ---- per-geode uniform: this geode's local-to-root matrix ----
    for (auto &kv : m_geodeClip)
    {
        osg::Geode *g = kv.first;
        if (!g)
            continue;
        osg::NodePathList paths = g->getParentalNodePaths(root);
        if (paths.empty())
            continue;
        kv.second.worldMatrix->set(osg::Matrixf(localToWorldBelowRoot(paths.front())));
    }

}

// ---------------------------------------------------------------------------
// setup (config)
// ---------------------------------------------------------------------------

void ClipPlugin::loadSetup()
{
    if (!m_cfgTargets)
        return;

    // a (re)loaded setup means the config is in charge again
    m_manual = false;
    syncSetup();
}

void ClipPlugin::saveSetup()
{
    if (!m_cfgTargets || !m_cfgBoxes)
        return;

    // the targets, in the order they were added
    std::vector<std::string> targetNames;
    targetNames.reserve(m_targets.size());
    for (const auto &t : m_targets)
        targetNames.push_back(t.name);

    // the boxes, as world-space AABBs in ObjectsRoot space
    std::vector<std::string> boxStrings;
    osg::Group *root = cover->getObjectsRoot();
    boxStrings.reserve(m_boxes.size());
    for (const auto &b : m_boxes)
    {
        if (!b || b->getNumParents() == 0)
            continue;
        osg::Vec3 lo, hi;
        b->worldAABB(root, lo, hi);
        const std::string s = boxString(lo, hi);
        if (!s.empty())
            boxStrings.push_back(s); // empty = non-finite bounds; never persist those
    }

    // writing the PerModel entries pushes them into the workspace (the main
    // object's .cover sidecar); the updaters fire loadSetup(), which is a
    // no-op because the scene now already matches the config
    *m_cfgTargets = targetNames;
    *m_cfgBoxes = boxStrings;
    *m_cfgShowBoxes = m_showBoxes;

    // The sidecar is only written to disk on a clean shutdown, so a
    // Ctrl+C / kill / window-close exit would lose the saved setup. Flush
    // it immediately so the save survives any kind of quit.
    bool flushed = coVRFileManager::instance() &&
                   coVRFileManager::instance()->flushSidecar();

    m_manual = true; // the config now mirrors the scene; no auto-apply wanted
    updateUi();
    if (m_ui)
        m_ui->setStatusLabel("Setup saved: " + std::to_string(targetNames.size()) +
                             " target(s), " + std::to_string(boxStrings.size()) + " box(es)" +
                             (flushed ? "" : " (no sidecar - no local file loaded)"));
    std::fprintf(stderr, "CLIP: saved setup -> %zu target(s), %zu box(es), showBoxes=%d, sidecar flushed=%d\n",
                 targetNames.size(), boxStrings.size(), (int)m_showBoxes, (int)flushed);
}

void ClipPlugin::syncSetup()
{
    if (m_manual || !m_cfgTargets)
        return;

    // apply every configured target that is not active yet (by name), and
    // drop targets that are no longer configured
    const auto &cfgTargets = m_cfgTargets->value();

    for (const auto &t : m_targets)
    {
        if (std::find(cfgTargets.begin(), cfgTargets.end(), t.name) == cfgTargets.end())
            removeTarget(t.name);
    }
    for (const std::string &name : cfgTargets)
    {
        if (name.empty() || m_targetIndex.count(name))
            continue;
        addTarget(name);
    }

    // the configured boxes (created/updated/removed to match the config, and
    // the live boxes are persisted back into the config)
    syncBoxes();

    // the configured showBoxes flag
    if (m_cfgShowBoxes)
        setBoxesVisible(m_cfgShowBoxes->value());
}

// ---------------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------------

void ClipPlugin::updateUi()
{
    if (!m_ui)
        return;

    std::string text = "Targets: ";
    if (m_targets.empty())
        text += "(none)";
    else
    {
        for (size_t i = 0; i < m_targets.size(); ++i)
            text += (i ? ", " : "") + m_targets[i].name;
    }
    text += " | Boxes: " + std::to_string(m_boxes.size());
    m_ui->setStatusLabel(text);
}

// ---------------------------------------------------------------------------
// coSelectionListener + scene change hooks
// ---------------------------------------------------------------------------

bool ClipPlugin::selectionChanged()
{
    // only act while a Clip pick mode is active; otherwise leave the
    // Selection/Move plugins' selection untouched (boxes are ordinary
    // selectable objects, so the user can also pick them with the Selection
    // plugin and move them with the Move plugin)
    if (m_mode == ClipMode::None)
    {
        // highlight the selected box, if any, and track the selection in
        // the box size sliders
        ClipBoxNode *selBox = selectedBox();
        for (const auto &box : m_boxes)
            box->setSelected(box.get() == selBox);
        updateBoxSizeUi();
        return true;
    }

    auto selection = coVRSelectionManager::instance()->getSelectionList();
    if (selection.empty())
    {
        // deselected while a pick mode was active: keep the mode, wait for
        // the next selection
        return true;
    }

    osg::Node *node = selection.back().get();
    auto *geode = dynamic_cast<osg::Geode *>(node);
    if (!geode && node)
    {
        // the selection may have grabbed a wrapper; find the first geode inside
        std::vector<osg::Geode *> found;
        GeodeAllVisitor visitor(found);
        node->accept(visitor);
        if (!found.empty())
            geode = found[0];
    }
    if (!geode)
        return true;

    // ignore our own box nodes as pick targets
    if (dynamic_cast<ClipBoxNode *>(topObjectOf(geode)))
        return true;

    std::string name = displayNameOf(geode);
    if (name.empty())
        return true;

    switch (m_mode)
    {
    case ClipMode::PickTarget:
        // exclusive picking: the newly selected target replaces the
        // previously picked one, which restores its default lighting
        if (!m_interactiveTarget.empty() && m_interactiveTarget != name)
            removeTarget(m_interactiveTarget);
        addTarget(name, true);
        break;
    case ClipMode::BoxFromObject:
        boxFromObject(geode, name);
        break;
    case ClipMode::AddBoxAtHit:
        addBoxAt(cover->getIntersectionHitPointWorld() * cover->getInvBaseMat());
        break;
    default:
        break;
    }

    m_manual = true;
    updateUi();
    return true;
}

bool ClipPlugin::pickedObjChanged()
{
    return true;
}

void ClipPlugin::addNodeFromPlugin(osg::Node *node, const RenderObject *ro, coVRPlugin *addingPlugin)
{
    (void)node;
    (void)ro;
    (void)addingPlugin;
    // a new COVISE object may match the configured setup; syncSetup()
    // re-resolves the objects by name
    syncSetup();
}

void ClipPlugin::removeNode(osg::Node *node, bool isGroup, osg::Node *realNode)
{
    (void)isGroup;
    (void)realNode;
    (void)node;
    // a removed geode is dropped by reconcileTargets() on the next frame
    // (it restores the clip shader state of expired pages)
}

void ClipPlugin::removeObject(const char *objName, bool replaceFlag)
{
    (void)replaceFlag;
    if (!objName)
        return;

    // the config names the object, but the scene top-level node may be named
    // differently (file objects carry their path); resolve before comparing
    const std::string name = objName;
    for (const auto &t : m_targets)
    {
        osg::Node *obj = topNodeOf(name);
        if (!obj)
            continue;
        if (t.topNode.get() == obj || t.name == name ||
            (obj->getName() == t.name) ||
            matchName(t.name, name) || matchName(name, t.name))
            removeTarget(t.name);
    }
}

COVERPLUGIN(ClipPlugin)
