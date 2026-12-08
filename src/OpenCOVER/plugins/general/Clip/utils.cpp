#include "utils.h"
#include "ClipShaderConfig.h"
#include "ClipShared.h"
#include <osg/MatrixTransform>
#include <osg/Shader>
#include <osgDB/FileUtils>
#include <cstdlib>
#include <string>

namespace clip
{
osg::Matrix localToWorldBelowRoot(const osg::NodePath &path)
{
    osg::Matrix m;
    for (unsigned int i = 1; i < path.size(); ++i) // skip path[0] = root (maps root->root)
    {
        osg::Transform *t = path[i]->asTransform();
        if (t)
            t->computeLocalToWorldMatrix(m, 0); // virtual: handles RELATIVE/ABSOLUTE + per-class matrix
    }
    return m;
}
namespace visitor
{

    void GeodeAllVisitor::apply(osg::Node &n)
    {
        // never collect our own box nodes
        if (n.getName().find(CLIP_BOX_PREFIX) == 0)
            return;
        traverse(n);
    }

    void NameSearchVisitor::apply(osg::Node &n)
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
}
namespace shader
{
    osg::ref_ptr<osg::Shader> loadClipShader(const std::string &filename, osg::Shader::Type type)
    {
        const std::string relPath = std::string(clip_shaders::kShaderRelDir) + "/" + filename;

        std::vector<std::string> candidates;
        if (const char *coviseDir = std::getenv("COVISEDIR"))
        {
            candidates.push_back(std::string(coviseDir) + "/" + relPath);
        }
        candidates.push_back(relPath);

        for (const auto &candidate : candidates)
        {
            if (osgDB::fileExists(candidate))
            {
                return osg::Shader::readShaderFile(type, candidate);
            }
        }

        const std::string found = osgDB::findDataFile(relPath);
        if (!found.empty())
        {
            return osg::Shader::readShaderFile(type, found);
        }

        return nullptr;
    }
}
}
