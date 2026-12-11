/*
//  Author : Marko Djuric
//  Date   : 28.10.2026

Cuts axis-aligned, world-space rectangular voids out of one or more target
objects (e.g. photogrammetry terrain). This is v2 of the plugin: instead of
the old GL stencil/depth-shadow machinery (clones of void objects, three
pre-pass render bins), the cut is done per pixel in a GLSL 150 shader that is
injected into every geode of a clipped target:

  - the vertex shader passes the vertex's *root-space* position and its
    normal through,
  - the fragment shader tests that position against up to 16 axis-aligned
    boxes (fed as `clipBoxMin[i]` / `clipBoxMax[i]` uniforms) and discards
    the fragments that fall inside any box.

Discarding (rather than fading) keeps the target in the opaque render bin,
so depth writing and sorting stay as they were and whatever is behind the
hole shows through.

The boxes are first-class scene nodes (`ClipBoxNode`, a `MatrixTransform`
with ghost cube geometry) under the ObjectsRoot, so they are ordinary
movable/selectable objects:

  - auto mode: picking an object creates a box matching its world AABB,
  - manual mode: a default 10 x 2 x 10 box is created with its bottom corner
    at the current intersection hit point.

A box's AABB is maintained from its world transform every frame; the shader
uniforms (shared `clipBox*` uniforms + a per-geode `clipWorldMatrix`) are
refreshed in `preFrame()`. Because the boxes live in the same space as the
objects, moving a box (or the target) with the Move plugin updates the cut
automatically.

The injected fragment shader takes over the fixed-function pipeline, so it
reproduces the target's own look: material (or vertex color) times an
optional base texture, lit by the scene headlight (ambient + Lambert).
Everything the shader overrides is saved per geode and restored exactly when
the target is removed or the plugin is destroyed.

Multiple targets and multiple boxes are supported; the setup (targets +
boxes) can be stored in the plugin's config file and re-applied on (re)load.
*/

#ifndef CLIP_PLUGIN_H
#define CLIP_PLUGIN_H

#include <cover/ui/Owner.h>
#include <cover/coVRPlugin.h>
#include <cover/coVRNavigationManager.h>
#include <cover/coVRSelectionManager.h>
#include <OpenConfig/value.h>
#include <OpenConfig/array.h>

#include <osg/Matrix>
#include <osg/Vec3>
#include <osg/Material>
#include <osg/Depth>
#include <osg/Texture>
#include <osg/Uniform>
#include <osg/Program>

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "ClipShared.h"

using namespace opencover;

namespace osg
{
class Group;
}

class ClipBoxNode;
class ClipUIManager;

class ClipPlugin : public coVRPlugin, public ui::Owner, public coSelectionListener
{
public:
    ClipPlugin();
    ~ClipPlugin() override;

    bool init() override;
    bool destroy() override;
    void preFrame() override;
    void postFrame() override;

    // coSelectionListener
    bool selectionChanged() override;
    bool pickedObjChanged() override;

    void addNodeFromPlugin(osg::Node *node, const RenderObject *ro, coVRPlugin *addingPlugin) override;
    void removeNode(osg::Node *node, bool isGroup, osg::Node *realNode) override;
    void removeObject(const char *objName, bool replaceFlag) override;

private:
    // a clipped target: its top-level object node + the node that is
    // actually clipped (the whole object or a named sub-node such as a
    // photogrammetry tile) + the geodes the clip shader is applied to
    struct Target
    {
        std::string name;
        osg::ref_ptr<osg::Node> topNode;
        osg::ref_ptr<osg::Node> clipNode; // geodes are collected under this one
        std::vector<osg::Geode *> geodes; // live geodes (non-owning)
    };

    void initUI();

    // ---- scene-graph helpers (helper-wrapped / paged objects) ----
    // set the active pick mode; entering a pick mode also switches the
    // navigation to Selection (and leaving it restores the previous mode)
    void setMode(ClipMode m);

    // the (top-level) object a node belongs to: the highest ancestor (skipping
    // selection/move helpers) whose parent is the ObjectsRoot; nullptr if none
    osg::Node *topObjectOf(osg::Node *node) const;
    // for a direct child of the objects root: the real object inside a helper
    // (if wrapped), else the child itself
    osg::Node *innerObjectOf(osg::Node *child) const;
    // match a configured name against a top-level node name (file-loaded
    // objects are named by their URL, so basenames and prefixes are compared)
    static bool matchName(const std::string &cfgName, const std::string &nodeName);
    // the top-level node of an object name (helper-aware); nullptr if not found
    osg::Node *topNodeOf(const std::string &name) const;
    // a geode carrying (or inside) the given name; nullptr if not found
    osg::Geode *findGeodeForName(const std::string &name) const;
    // the node that is actually clipped for a target name (the top-level
    // object itself, or the named sub-node carrying the name)
    osg::Node *findClipNode(const std::string &name) const;
    // the display name of a picked node: its top-level object name, or the
    // name of the picked node itself when it is a named sub-node
    std::string displayNameOf(osg::Node *node) const;
    // a geode's world AABB in ObjectsRoot space (drawable bounding boxes
    // transformed through the full parent chain)
    static void geodeWorldAABB(const osg::Geode *geode, osg::Vec3 &min, osg::Vec3 &max);

    // ---- targets ----
    void addTarget(const std::string &name, bool interactive = false);
    void removeTarget(const std::string &name);
    // keep each target's geode list in sync with the live scene (paged tiles
    // are added/expired while the plugin runs); applies the clip shader to new
    // geodes and restores geodes that disappeared
    void reconcileTargets();
    bool reconcileTargetGeodes(Target &target);

    // ---- boxes ----
    // create a box matching the picked object's world AABB
    void boxFromObject(osg::Geode *geode, const std::string &name);
    // create a default box with its bottom corner at the given point
    void addBoxAt(const osg::Vec3 &point);
    // create a box with an explicit world AABB (root space)
    void addBoxAABB(const osg::Vec3 &min, const osg::Vec3 &max);
    void removeLastBox();
    void setBoxesVisible(bool visible);
    void clearAll();
    // format a world AABB as a config box string "minX,minY,minZ,maxX,maxY,maxZ"
    static std::string boxString(const osg::Vec3 &lo, const osg::Vec3 &hi);
    // the currently selected box (first box in the Selection plugin's
    // selection); nullptr if none is selected
    ClipBoxNode *selectedBox() const;
    // sync the box size X/Y/Z sliders with `box` (or the currently selected
    // box when null); parks them at the default size when no box is tracked
    void updateBoxSizeUi(ClipBoxNode *box = nullptr);
    // set the box's world extent to the given size, keeping its center fixed
    // (called from the resize X/Y/Z sliders)
    void setBoxSize(ClipBoxNode *box, const osg::Vec3 &size);
    // the box size sliders were dragged: resize the selected box to the
    // given world size (center kept fixed); parks the sliders when no box
    // is selected
    void boxSizeDrag(const osg::Vec3 &size);
    static bool parseBoxString(const std::string &s, osg::Vec3 &lo, osg::Vec3 &hi);

    // ---- clip shader injection ----
    // attach the shared clip program + uniforms (and restore later) to one
    // geode, or detach it and restore the original state
    void applyClipToGeode(osg::Geode *geode);
    void removeClipFromGeode(osg::Geode *geode);
    // the material/vertex-color/texture properties of a geode's
    // drawables, sampled once when the clip is applied
    static bool geodeHasVertexColor(const osg::Geode *geode);
    static osg::Texture *geodeTexture(osg::Geode *geode, int &unit);
    // per-frame: rebuild the shared box arrays from the current box list,
    // and the per-geode world matrices
    void syncClipUniforms();

    // ---- setup (config) ----
    void loadSetup();
    void syncSetup();
    // write the live state (targets, boxes, showBoxes) back into the plugin
    // config so it can be re-applied later; for a file-loaded main object the
    // PerModel entries are additionally persisted to its .cover sidecar
    // (written to disk when the file/COVER closes)
    void saveSetup();
    // keep the configured `boxes` in sync with the scene: configured boxes
    // are created, moved/resized in place (matched by center proximity), and
    // boxes that used to be configured but no longer are removed. Boxes the
    // user created manually are kept (they are not part of the config).
    void syncBoxes();

    void updateUi();

    ClipMode m_mode = ClipMode::None;
    // the navigation mode that was active before a pick mode switched the
    // navigation to Selection; restored when the pick mode is left
    coVRNavigationManager::NavMode m_savedNavMode = coVRNavigationManager::NavNone;
    bool m_manual = false; // user interacted -> config no longer auto-applies
    // the target added by the last interactive pick; picking a different
    // object in PickTarget mode removes it again (back to default lighting)
    std::string m_interactiveTarget;

    std::vector<Target> m_targets;
    std::map<std::string, size_t> m_targetIndex; // target name -> index into m_targets

    std::vector<osg::ref_ptr<ClipBoxNode> > m_boxes;
    bool m_showBoxes = true;

    // shared shader program (one instance, attached to all clipped geodes)
    osg::ref_ptr<osg::Program> m_program;
    // per-frame shared uniforms (same instance attached to every geode)
    osg::ref_ptr<osg::Uniform> m_boxMin;
    osg::ref_ptr<osg::Uniform> m_boxMax;
    osg::ref_ptr<osg::Uniform> m_boxCount;

    // per-geode state: everything the clip shader overrides is saved here so
    // it can be restored exactly (material, texture, depth, vertex color)
    struct GeodeClipSave
    {
        osg::ref_ptr<osg::Uniform> worldMatrix; // this geode's clipWorldMatrix
        osg::ref_ptr<osg::Uniform> texUnitUniform; // this geode's clipBaseTexture
        osg::ref_ptr<osg::Uniform> hasTexture; // this geode's clipHasTexture
        osg::ref_ptr<osg::Uniform> hasVertexColor; // this geode's clipHasVertexColor
        osg::ref_ptr<osg::Material> material; // original material (if any)
        osg::ref_ptr<osg::Texture> texture; // original texture at `texUnit` (if any)
        int texUnit = 0;
        bool hadTextureAttribute = false; // texture was bound at the geode level
        osg::ref_ptr<osg::Depth> depth; // original depth (if any)
        bool hadDepth = false;
        bool vertexColor = false;
    };
    std::map<osg::Geode *, GeodeClipSave> m_geodeClip; // geode -> clip is applied

    // the plugin's whole UI (menu, buttons, status label, box size sliders);
    // the UI logic lives in ClipUIManager, which reports user actions back
    // to this class through callbacks
    std::unique_ptr<ClipUIManager> m_ui;

    std::unique_ptr<ConfigStringArray> m_cfgTargets;
    std::unique_ptr<ConfigStringArray> m_cfgBoxes;
    std::unique_ptr<ConfigBool> m_cfgShowBoxes;
    // names of the boxes that were (re)created/updated from the config; only
    // those are removed when they disappear from the config (boxes the user
    // created manually are kept)
    std::set<std::string> m_cfgBoxApplied;
};

#endif
