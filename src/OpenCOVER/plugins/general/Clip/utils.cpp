#include "utils.h"
#include "ClipShared.h"
#include <osg/MatrixTransform>

namespace clip {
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
namespace visitor {
    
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
}
