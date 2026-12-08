#pragma once
#include <osg/MatrixTransform>
#include "ClipShared.h"

namespace clip
{
// ---------------------------------------------------------------------------
// local-to-root matrix WITHOUT osg::computeLocalToWorld: the objects root is
// a ClipNode (an osg::Camera), and the free osg::computeLocalToWorld skips
// absolute/root cameras -- once the root has a parent (i.e. after scene setup)
// it silently drops the whole chain and returns identity.  Instead walk the
// path manually and apply each node's virtual computeLocalToWorldMatrix, which
// is correct for both MatrixTransform and Camera and stable across frames.
// The path runs root->...->node; the root itself maps root space to itself.
// ---------------------------------------------------------------------------
osg::Matrix localToWorldBelowRoot(const osg::NodePath &path);

namespace visitor
{

    // ---------------------------------------------------------------------------
    // scene-graph visitors (file scope: used by the ClipPlugin methods too)
    // ---------------------------------------------------------------------------

    // collect all geodes in a subtree
    class GeodeAllVisitor : public osg::NodeVisitor
    {
    public:
        explicit GeodeAllVisitor(std::vector<osg::Geode *> &result)
            : osg::NodeVisitor(TRAVERSE_ALL_CHILDREN)
            , m_result(result)
        {
        }

        void apply(osg::Geode &geode) override { m_result.push_back(&geode); }

        void apply(osg::Node &n) override
        {
            // never collect our own box nodes
            if (n.getName().find(CLIP_BOX_PREFIX) == 0)
                return;
            traverse(n);
        }

    private:
        std::vector<osg::Geode *> &m_result;
    };

    // find the first node carrying an exact name inside a subtree
    class NameSearchVisitor : public osg::NodeVisitor
    {
    public:
        explicit NameSearchVisitor(const std::string &name)
            : osg::NodeVisitor(TRAVERSE_ALL_CHILDREN)
            , m_name(name)
        {
        }

        osg::Node *node = nullptr;

        void apply(osg::Node &n) override
        {
            if (node)
                return;
            if (n.getName().find(CLIP_BOX_PREFIX) == 0)
                return;
            if (n.getName() == m_name)
            {
                node = &n;
                return;
            }
            traverse(n);
        }

    private:
        const std::string &m_name;
    };
}
}
