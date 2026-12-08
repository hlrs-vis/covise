#pragma once
#include <osg/MatrixTransform>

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
        void apply(osg::Node &n) override;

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

        void apply(osg::Node &n) override;
        osg::Node *node = nullptr;

    private:
        const std::string &m_name;
    };
}

namespace shader
{
    osg::ref_ptr<osg::Shader> loadClipShader(const std::string &filename, osg::Shader::Type type);
}
}
