#include <osg/Geode>
#include <osg/Geometry>
#include <osg/MatrixTransform>
#include <osg/Material>
#include <osg/NodeVisitor>
#include <osg/Transform>
#include <osg/TriangleIndexFunctor>
#include <osgDB/ReadFile>
#include <osgDB/WriteFile>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;
constexpr double TILE_SIZE = 1000.0;

struct TileKey {
    long long x, y;
    bool operator<(const TileKey& r) const { return x < r.x || (x == r.x && y < r.y); }
};

struct MaterialKey {
    bool hasMaterial = false;
    std::array<double, 35> values{};
    bool operator<(const MaterialKey& r) const {
        if (hasMaterial != r.hasMaterial) return hasMaterial < r.hasMaterial;
        return values < r.values;
    }
};

static const osg::Material* findMaterial(const osg::StateSet* state) {
    return state ? dynamic_cast<const osg::Material*>(state->getAttribute(osg::StateAttribute::MATERIAL)) : nullptr;
}

static MaterialKey makeMaterialKey(const osg::Material* material) {
    MaterialKey key;
    if (!material) return key;
    key.hasMaterial = true;
    size_t i = 0;
    for (osg::Material::Face face : {osg::Material::FRONT, osg::Material::BACK}) {
        for (const osg::Vec4& c : {material->getAmbient(face), material->getDiffuse(face),
                                   material->getSpecular(face), material->getEmission(face)}) {
            for (int component = 0; component < 4; ++component) key.values[i++] = c[component];
        }
        key.values[i++] = material->getShininess(face);
    }
    key.values[i] = material->getColorMode();
    return key;
}

struct Vertex {
    osg::Vec3d p;
    osg::Vec3 n;
    osg::Vec4 c;
    osg::Vec2 t;
};

static Vertex mix(const Vertex& a, const Vertex& b, double u) {
    Vertex r;
    r.p = a.p + (b.p - a.p) * u;
    r.n = a.n + (b.n - a.n) * static_cast<float>(u);
    if (r.n.length2() > 0) r.n.normalize();
    r.c = a.c + (b.c - a.c) * static_cast<float>(u);
    r.t = a.t + (b.t - a.t) * static_cast<float>(u);
    return r;
}

static std::vector<Vertex> clip(const std::vector<Vertex>& in, int axis, double edge, bool keepGreater) {
    std::vector<Vertex> out;
    if (in.empty()) return out;
    auto coord = [axis](const Vertex& v) { return axis == 0 ? v.p.x() : v.p.y(); };
    auto inside = [&](const Vertex& v) { return keepGreater ? coord(v) >= edge : coord(v) <= edge; };
    Vertex prev = in.back();
    bool prevIn = inside(prev);
    for (const Vertex& cur : in) {
        const bool curIn = inside(cur);
        if (curIn != prevIn) {
            const double d = coord(cur) - coord(prev);
            if (std::abs(d) > 1e-15) out.push_back(mix(prev, cur, (edge - coord(prev)) / d));
        }
        if (curIn) out.push_back(cur);
        prev = cur;
        prevIn = curIn;
    }
    return out;
}

struct TriangleCollector {
    const osg::Geometry& geometry;
    osg::Matrixd matrix;
    std::map<TileKey, osg::ref_ptr<osg::Geometry>>& tiles;
    const osg::Vec3Array* normals;
    const osg::Vec4Array* colors;
    const osg::Vec2Array* texcoords;
    bool normalPerVertex, colorPerVertex;
    const osg::Vec3Array* vertexArray;

    TriangleCollector(const osg::Geometry& g, const osg::Matrixd& m,
                      std::map<TileKey, osg::ref_ptr<osg::Geometry>>& output)
        : geometry(g), matrix(m), tiles(output), normals(nullptr), colors(nullptr),
          texcoords(nullptr), normalPerVertex(false), colorPerVertex(false), vertexArray(nullptr) {}

    void operator()(unsigned int ia, unsigned int ib, unsigned int ic) {
        if (!vertexArray || ia >= vertexArray->size() || ib >= vertexArray->size() || ic >= vertexArray->size()) return;
        unsigned ids[3] = {ia, ib, ic};
        std::vector<Vertex> tri(3);
        for (int k = 0; k < 3; ++k) {
            const unsigned i = ids[k];
            tri[k].p = osg::Vec3d((*vertexArray)[i]) * matrix;
            tri[k].n = normals && normals->size() ? (*normals)[normalPerVertex ? std::min<unsigned>(i, normals->size()-1) : 0] : osg::Vec3(0,0,1);
            if (normals && tri[k].n.length2() > 0) {
                tri[k].n = osg::Matrixd::transform3x3(tri[k].n, osg::Matrixd::inverse(matrix));
                tri[k].n.normalize();
            }
            tri[k].c = colors && colors->size() ? (*colors)[colorPerVertex ? std::min<unsigned>(i, colors->size()-1) : 0] : osg::Vec4(1,1,1,1);
            tri[k].t = texcoords && i < texcoords->size() ? (*texcoords)[i] : osg::Vec2();
        }
        if (!normals || normals->empty()) {
            osg::Vec3 faceNormal=(osg::Vec3(tri[1].p-tri[0].p) ^ osg::Vec3(tri[2].p-tri[0].p));
            if (faceNormal.length2() > 0) faceNormal.normalize();
            for (auto& v : tri) v.n=faceNormal;
        }
        // Jedes Dreieck wird anhand seines Schwerpunkts genau einer Kachel
        // zugeordnet. Seine Eckpunkte bleiben unverändert, auch wenn es eine
        // Kachelgrenze überschreitet.
        const double centerX=(tri[0].p.x()+tri[1].p.x()+tri[2].p.x())/3.0;
        const double centerY=(tri[0].p.y()+tri[1].p.y()+tri[2].p.y())/3.0;
        const long long x=static_cast<long long>(std::floor(centerX/TILE_SIZE));
        const long long y=static_cast<long long>(std::floor(centerY/TILE_SIZE));
        auto& dst=tiles[{x,y}];
        if (!dst) {
            dst = new osg::Geometry;
            dst->setStateSet(geometry.getStateSet() ? static_cast<osg::StateSet*>(geometry.getStateSet()->clone(osg::CopyOp::DEEP_COPY_ALL)) : nullptr);
            dst->setUseDisplayList(false); dst->setUseVertexBufferObjects(true);
            dst->setVertexArray(new osg::Vec3Array);
            dst->setNormalArray(new osg::Vec3Array, osg::Array::BIND_PER_VERTEX);
            dst->setColorArray(new osg::Vec4Array, osg::Array::BIND_PER_VERTEX);
            dst->setTexCoordArray(0, new osg::Vec2Array);
        }
        auto* vs=static_cast<osg::Vec3Array*>(dst->getVertexArray());
        auto* ns=static_cast<osg::Vec3Array*>(dst->getNormalArray());
        auto* cs=static_cast<osg::Vec4Array*>(dst->getColorArray());
        auto* ts=static_cast<osg::Vec2Array*>(dst->getTexCoordArray(0));
        const auto first=static_cast<GLint>(vs->size());
        for (const Vertex& v : tri) {
            vs->push_back(osg::Vec3(v.p.x()-x*TILE_SIZE, v.p.y()-y*TILE_SIZE, v.p.z()));
            ns->push_back(v.n); cs->push_back(v.c); ts->push_back(v.t);
        }
        dst->addPrimitiveSet(new osg::DrawArrays(osg::PrimitiveSet::TRIANGLES, first, 3));
    }

    void collect();
};

struct TriangleCallback {
    TriangleCollector* collector = nullptr;
    void operator()(unsigned int a, unsigned int b, unsigned int c) {
        collector->operator()(a, b, c);
    }
};

struct TriangleIndexAdapter : osg::TriangleIndexFunctor<TriangleCallback> {
    explicit TriangleIndexAdapter(TriangleCollector& c) {
        static_cast<TriangleCallback&>(*this).collector = &c;
    }
};

void TriangleCollector::collect() {
    vertexArray = dynamic_cast<const osg::Vec3Array*>(geometry.getVertexArray());
    if (!vertexArray) return;
    normals = dynamic_cast<const osg::Vec3Array*>(geometry.getNormalArray());
    colors = dynamic_cast<const osg::Vec4Array*>(geometry.getColorArray());
    texcoords = dynamic_cast<const osg::Vec2Array*>(geometry.getTexCoordArray(0));
    normalPerVertex = geometry.getNormalBinding() == osg::Geometry::BIND_PER_VERTEX;
    colorPerVertex = geometry.getColorBinding() == osg::Geometry::BIND_PER_VERTEX;
    TriangleIndexAdapter functor(*this);
    const_cast<osg::Geometry&>(geometry).accept(functor);
}

class GeodeGatherer : public osg::NodeVisitor {
public:
    explicit GeodeGatherer(const osg::StateSet* rootState)
        : osg::NodeVisitor(TRAVERSE_ALL_CHILDREN), rootState(rootState) {}
    std::map<TileKey, std::map<MaterialKey, osg::ref_ptr<osg::Geode>>> tiles;
    const osg::StateSet* rootState;
    void apply(osg::Geode& geode) override {
        const osg::Matrixd matrix = osg::computeLocalToWorld(getNodePath());
        for (unsigned int i=0; i<geode.getNumDrawables(); ++i) {
            auto* geometry=dynamic_cast<osg::Geometry*>(geode.getDrawable(i));
            if (!geometry) continue;
            std::map<TileKey, osg::ref_ptr<osg::Geometry>> split;
            TriangleCollector collector(*geometry,matrix,split);
            collector.collect();
            const osg::StateSet* geometryState = geometry->getStateSet();
            const osg::Material* material = findMaterial(geometryState);
            if (!material) material = findMaterial(geode.getStateSet());
            if (!material) material = findMaterial(rootState);
            const MaterialKey materialKey = makeMaterialKey(material);
            for (auto& item:split) {
                auto& out=tiles[item.first][materialKey];
                if (!out) {
                    out=new osg::Geode;
                    if (geode.getStateSet()) out->setStateSet(static_cast<osg::StateSet*>(geode.getStateSet()->clone(osg::CopyOp::DEEP_COPY_ALL)));
                    if (material) {
                        if (!out->getStateSet()) out->setStateSet(new osg::StateSet);
                        out->getStateSet()->setAttributeAndModes(
                            static_cast<osg::StateAttribute*>(material->clone(osg::CopyOp::DEEP_COPY_ALL)),
                            osg::StateAttribute::ON);
                    }
                }
                out->addDrawable(item.second.get());
            }
        }
        traverse(geode);
    }
};

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: ive_tiler <input.ive> <output-directory>\n";
        return 2;
    }
    const std::string input=argv[1];
    const fs::path outputDir=argv[2];
    osg::ref_ptr<osg::Node> root=osgDB::readNodeFile(input);
    if (!root) { std::cerr << "Fehler: Eingabedatei konnte nicht gelesen werden: " << input << "\n"; return 1; }
    GeodeGatherer gatherer(root->getStateSet());
    root->accept(gatherer);
    if (gatherer.tiles.empty()) { std::cerr << "Keine Dreiecksgeometrie gefunden; es wurden keine Dateien erzeugt.\n"; return 0; }
    std::error_code ec;
    fs::create_directories(outputDir,ec);
    if (ec) { std::cerr << "Fehler beim Erstellen des Ausgabeordners: " << ec.message() << "\n"; return 1; }
    size_t written=0;
    const std::string inputStem=fs::path(input).stem().string();
    for (const auto& item:gatherer.tiles) {
        osg::ref_ptr<osg::MatrixTransform> tileRoot=new osg::MatrixTransform;
        tileRoot->setMatrix(osg::Matrixd::translate(item.first.x*TILE_SIZE, item.first.y*TILE_SIZE, 0.0));
        if (auto* mt=dynamic_cast<osg::MatrixTransform*>(root.get()); mt && mt->getStateSet())
            tileRoot->setStateSet(static_cast<osg::StateSet*>(mt->getStateSet()->clone(osg::CopyOp::DEEP_COPY_ALL)));
        for (const auto& group : item.second) tileRoot->addChild(group.second.get());
        const fs::path path=outputDir/(inputStem+"_"+std::to_string(item.first.x)+"_"+std::to_string(item.first.y)+".ive");
        std::cout << "Schreibe Kachel " << (written+1) << "/" << gatherer.tiles.size() << ": " << path.string()
                  << " (" << item.second.size() << " Materialien)\n";
        if (!osgDB::writeNodeFile(*tileRoot,path.string())) { std::cerr << "Fehler beim Schreiben: " << path.string() << "\n"; return 1; }
        ++written;
    }
    std::cout << "Fertig: " << written << " belegte Kacheln exportiert.\n";
    return 0;
}
