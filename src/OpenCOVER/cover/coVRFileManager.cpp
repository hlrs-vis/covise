/* This file is part of COVISE.

   You can use it under the terms of the GNU Lesser General Public License
   version 2.1 or later, see lgpl-2.1.txt.

 * License: LGPL 2+ */

#include "coVRFileManager.h"
#include "coHud.h"

#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <locale>
#include <thread>
#include <unordered_set>

#include "coTabletUI.h"
#include "coVRCommunication.h"
#include "coVRConfig.h"
#include "coVRIOReader.h"
#include "coVRMSController.h"
#include "coVRPartner.h"
#include "coVRPluginList.h"
#include "coVRPluginSupport.h"
#include "coVRRenderer.h"
#include "OpenCOVER.h"
#include "SidecarConfigBridge.h"
#include "ui/Action.h"
#include "ui/Button.h"
#include "ui/FileBrowser.h"
#include "ui/Group.h"
#include "ui/Menu.h"
#include "ui/Owner.h"
#include "VRRegisterSceneGraph.h"
#include "VRSceneGraph.h"
#include "VRViewer.h"
#include <config/CoviseConfig.h>
#include <net/covise_host.h>
#include <net/message.h>
#include <util/coFileUtil.h>
#include <util/coHashIter.h>
#include <util/string_util.h>
#include <util/unixcompat.h>
#include <vrb/client/VRBClient.h>
#include <grmsg/coGRSetViewpointFile.h>

#include <boost/filesystem/exception.hpp>
#include <boost/filesystem/operations.hpp>
#include <boost/filesystem/path.hpp>
#include <boost/locale.hpp>
#include <fcntl.h>
#include <regex>
#include <osg/Identifier>
#include <osg/Texture2D>
#include <osgDB/FileNameUtils>
#include <osgDB/FileUtils>
#include <osgText/Font>
#include <PluginUtil/PluginMessageTypes.h>

#include <OpenConfig/access.h>
#include <OpenConfig/array.h>
#include <OpenConfig/file.h>
#include <OpenConfig/value.h>

#ifdef HAVE_LIBCURL
#include <HTTPClient/CURL/request.h>
#include <HTTPClient/CURL/methods.h>
#endif

#ifdef __DARWIN_OSX__
#include <Carbon/Carbon.h>
#endif

// undef this to get no START/END messaged
#undef VERBOSE

#ifdef VERBOSE
#define START(msg) fprintf(stderr, "START: %s\n", (msg))
#define END(msg) fprintf(stderr, "END:   %s\n", (msg))
#else
#define START(msg)
#define END(msg)
#endif

using namespace covise;
namespace fs = boost::filesystem;
namespace opencover
{
namespace detail{

static inline bool starts_with(const std::string& s, const std::string& prefix)
{
    return s.compare(0, prefix.size(), prefix) == 0;
}

static inline bool iequals(const std::string &a, const std::string &b)
{
    return a.size() == b.size()
        && std::equal(a.begin(), a.end(), b.begin(),
            [](unsigned char x, unsigned char y){ return std::tolower(x) == std::tolower(y); });
}

static std::vector<std::string> collectPluginSearchDirs()
{
    std::vector<std::string> dirs;

    auto* reg = osgDB::Registry::instance();
    auto libDirs = reg->getLibraryFilePathList();
    dirs.insert(dirs.end(), libDirs.begin(), libDirs.end());

#ifdef _WIN32
    // add application directory
    char exePath[MAX_PATH] = {0};
    if (GetModuleFileNameA(nullptr, exePath, MAX_PATH))
    {
        std::filesystem::path p(exePath);
        dirs.emplace_back(p.parent_path().string());
    }
    // add PATH directories
    if (const char* pathEnv = std::getenv("PATH"))
    {
        std::string pathStr(pathEnv);
        size_t pos = 0;
        while (pos != std::string::npos)
        {
            size_t next = pathStr.find(';', pos);
            std::string dir = pathStr.substr(pos, next == std::string::npos ? next : next - pos);
            if (!dir.empty())
                dirs.emplace_back(dir);
            pos = (next == std::string::npos) ? next : next + 1;
        }
    }
#endif

    // deduplicate, keep only existing directories
    std::unordered_set<std::string> seen;
    std::vector<std::string> out;
    for (auto& d : dirs)
    {
        try {
            if (!d.empty() && std::filesystem::is_directory(d) && seen.insert(d).second)
                out.emplace_back(d);
        } catch (...) {
            // ignore invalid entries
        }
    }
    return out;
}

static void preloadOsgDbPlugins()
{
    auto* reg = osgDB::Registry::instance();
    const auto dirs = collectPluginSearchDirs();
    for (const auto& dir : dirs)
    {
        for (const auto& f : osgDB::getDirectoryContents(dir))
        {
            auto ext = std::filesystem::path(f).extension().string();
#ifdef _WIN32
            if (!osg::iequals(ext, ".dll")) continue;
#else
            if (ext != ".so" && ext != ".dylib") continue;
#endif
            const auto name = osgDB::getSimpleFileName(f);
            if (!starts_with(name, "osgdb_")) continue;

            const auto full = osgDB::concatPaths(dir, f);
            reg->loadLibrary(full);
        }
    }
}

std::map<std::string, std::vector<std::string>> getSupportedOsgExtentions() {
    //plugins are loaded lazily on demand, so we need to preload them first
    opencover::config::File configFile("supportedFormats");

    if (!configFile.exists()) {
        static bool pluginsPreloaded = false;
        if (!pluginsPreloaded) {
            preloadOsgDbPlugins();
            pluginsPreloaded = true;
        }
        osgDB::Registry* registry = osgDB::Registry::instance();
        
        // Get list of all ReaderWriter plugins
        osgDB::Registry::ReaderWriterList& rwList = registry->getReaderWriterList();
        std::vector<std::string> formats, descriptions, pluginNames;

        for (auto& rw : rwList) {
            for(auto ext : rw->supportedExtensions()) {
                formats.push_back(ext.first);
                descriptions.push_back(ext.second);
                pluginNames.push_back(rw->className());
            }
        }
        auto formatArray = configFile.array("supportedOsgFormats", "suffix", std::vector<std::string>{}, opencover::config::Flag::Default);
        *formatArray = formats;
        auto descriptionArray = configFile.array("supportedOsgFormatDescriptions", "description", std::vector<std::string>{}, opencover::config::Flag::Default);
        *descriptionArray = descriptions;
        auto pluginNameArray = configFile.array("supportedOsgFormatPluginNames", "pluginName", std::vector<std::string>{}, opencover::config::Flag::Default);
        *pluginNameArray = pluginNames;
        if(!configFile.save()) {
            std::cerr << "Could not open " << configFile.pathname() << " for writing supported formats" << std::endl;
            return std::map<std::string, std::vector<std::string>>{};
        }
    }
    auto formatArray = configFile.array<std::string>("supportedOsgFormats", "suffix");
    auto pluginNameArray = configFile.array<std::string>("supportedOsgFormatPluginNames", "pluginName");
    std::map<std::string, std::vector<std::string>> formatMap;
    for(size_t i=0; i<formatArray->value().size(); ++i) {
        formatMap[(*pluginNameArray)[i]].push_back((*formatArray)[i]);
    }
    return formatMap;
}


std::string getWriteFilterList(const std::map<std::string, std::vector<std::string>>& supportedExtensions)
{
    const std::vector<std::string> popularFilters = {
        "*.osg", "*.ive", "*.osgb", "*.osgt", "*.osgx",
        "*.obj", "*.stl", "*.3ds", "*.fbx", "*.iv", "*.dae"
    };
    
    std::string result;
    for (const auto& filter : popularFilters)
    {
        // Extract extension from filter (e.g., "*.osg" -> "osg")
        if (filter.size() > 2 && filter.substr(0, 2) == "*.")
        {
            std::string ext = filter.substr(2);
            // Check if this extension is in supportedExtensions
            for(auto & [pluginName, exts] : supportedExtensions)
            {
                if (std::find(exts.begin(), exts.end(), ext) != exts.end())
                {
                    result.append(filter);
                    result.append(";");
                }
            }
        }
    }
    return result;
}



} // namespace detail

const std::map<std::string, std::vector<std::string>> &coVRFileManager::getSupportedOsgExtentions() const {
    return m_supportedOsgExtentions;
}

coVRFileManager *coVRFileManager::s_instance = NULL;


Url::Url(const std::string &url)
{
    if (url.empty())
        return;

    auto it = url.begin();
    // must contain scheme and must begin with an alphabet character
    if (!isalpha(*it))
        return;

    std::locale C("C");
    for ( ; it != url.end(); ++it)
    {
        if (std::isalnum(*it, C))
            continue;
        if (*it == '+')
            continue;
        if (*it == '-')
            continue;
        if (*it == '.')
            continue;
        if (*it == ':')
            break;

        // weird character in URL scheme
        return;
    }
    if (it == url.end())
        return;
#ifdef WIN32
    // probably just a drive letter, not a URL scheme
    if (it - url.begin() <= 1)
        return;
#endif

    m_scheme = std::string(url.begin(), it);
    ++it;

    int numSlash = 0;
    auto authorityBegin = it;
    for ( ; it != url.end(); ++it)
    {
        if (numSlash >= 2)
            break;
        if (*it != '/')
            break;
        ++numSlash;
    }
    if (numSlash >= 2)
    {
        m_haveAuthority = true;
        auto slash = std::find(it, url.end(), '/');
        auto question = std::find(it, url.end(), '?');
        auto hash = std::find(it, url.end(), '#');
        auto end = slash;
        if (hash < end)
            end = hash;
        if (question < end)
            end = question;
        m_authority = decode(std::string(it, end));
        it = end;
    }
    else
    {
        // no authority
        it = authorityBegin;
    }

    auto question = std::find(it, url.end(), '?');
    auto hash = std::find(it, url.end(), '#');
    if (question == url.end())
    {
        m_path = decode(std::string(it, hash), true);
    }
    else
    {
        m_path = decode(std::string(it, question), true);
        it = question;
        ++it;
        hash = std::find(it, url.end(), '#');
        m_query = decode(std::string(it, hash));
    }
    it = hash;
    if (it != url.end())
        ++it;
    m_fragment = decode(std::string(it, url.end()));

    m_valid = true;
}

Url Url::fromFileOrUrl(const std::string &furl)
{
    Url url(furl);
    if (url.valid())
        return url;

    Url file;
    file.m_scheme = "file";
    file.m_path = furl;
    file.m_valid = true;
    return file;
}

std::string Url::decode(const std::string &str, bool path)
{
    return url_decode(str, path);
}

std::string Url::str() const
{
    if (!valid())
        return "(invalid)";

    if (scheme() == "file")
        return path();

    std::string str = scheme();
    str += ":";
    if (m_haveAuthority)
    {
        str += "//";
        str += authority();
    }
    str += path();
    if (!m_query.empty())
    {
        str += "?";
        str += m_query;
    }
    if (!m_fragment.empty())
    {
        str += "#";
        str += m_fragment;
    }

    return str;
}

std::string Url::extension() const
{
    if (!m_valid)
        return std::string();
    if (m_path.empty())
        return std::string();
    auto pos = m_path.find_last_of('.');
    if (pos == std::string::npos)
        return std::string();
    return m_path.substr(pos);
}

bool Url::valid() const
{
    return m_valid;
}

bool Url::isLocal() const
{
    return scheme() == "file";
}

const std::string &Url::scheme() const
{
    return m_scheme;
}

const std::string &Url::authority() const
{
    return m_authority;
}

const std::string &Url::path() const
{
    return m_path;
}

const std::string &Url::query() const
{
    return m_query;
}

const std::string &Url::fragment() const
{
    return m_fragment;
}

Url::Url()
{
}

std::ostream &operator<<(std::ostream &os, const Url &url)
{
    os << url.str();
    return os;
}

std::string shortenUrl(const Url &url, size_t length=20)
{
    return url.str();
}

struct LoadedFile: public osg::Observer
{
    LoadedFile(const Url &url, ui::Button *button=nullptr, bool isRoot=false)
        : url(url)
        , button(button)
        , isRoot(isRoot)
    {
        if  (button)
        {
            auto n = coVRFileManager::instance()->getFileName(url.str());
            if (n.length() == 0)
            {
                n = url.str();
            }
            button->setState(false);
            button->setCallback([this](bool state){
              setVisible(state);
              updateButton();
            });
            updateButton();
        }
    }
    
    ~LoadedFile()
    {
        if (cover->debugLevel(3)) {
            if (node)
                std::cerr << "coVRFileManager: LoadedFile: destroy " << url.str() << ", refcount=" << node->referenceCount() << std::endl;
            else
                std::cerr << "coVRFileManager: LoadedFile: destroy " << url.str() << ", NO NODE" << std::endl;
        }
    }

    void objectDeleted(void *d) override
    {
        auto *deleted = static_cast<osg::Referenced *>(d);
        std::cerr << "coVRFileManager: LoadedFile: parent of " << url.str() << " deleted" << std::endl;
        parents.erase(static_cast<osg::Group *>(deleted));
    }

    Url url;
    std::shared_ptr<ui::Button> button;

    bool isRoot = false;
    std::string key;
    osg::ref_ptr<osg::Node> node;
    std::set<osg::Group *> parents;
    const FileHandler *handler = nullptr;
    coVRIOReader *reader = nullptr;
    coTUIFileBrowserButton *filebrowser = nullptr;
    int loadCount = 0;

    int numInstances() const
    {
        return loadCount;
    }

    void updateButton() {
        if (!button)
            return;

        auto n = coVRFileManager::instance()->getFileName(url.str());
        if (n.length() == 0)
        {
            n = url.str();
        }
        //std::cerr << "updateButton: loadCount=" << loadCount << ", #parents=" << parents.size() << std::endl;
        if (numInstances() > 1)
            n += " (" + std::to_string(numInstances()) + "x)";
        button->setText(n);
    }

    void setVisible(bool state)
    {
        if (state) {
            if (node)
            {
                for (const auto &p : parents) {
                    p->addChild(node);
                    p->removeObserver(this);
                }
            }
            parents.clear();
        } else {
            while (node && node->getNumParents() > 0) {
                unsigned i = node->getNumParents() - 1;
                auto p = node->getParent(i);
                parents.emplace(p);
                p->addObserver(this);
                p->removeChild(node);
            }
        }
    }

    osg::Node *load();

    osg::Node *reload()
    {
        std::vector<osg::ref_ptr<osg::Group>> parents;
        while (node && node->getNumParents() > 0) {
            unsigned i = node->getNumParents() - 1;
            auto p = node->getParent(i);
            parents.emplace_back(p);
            p->removeChild(node);
        }

        int lc = loadCount;
        while (loadCount > 0)
            unload();
        assert(node == nullptr);
        node = nullptr;
        while (loadCount < lc)
            node = load();

        for (const auto &p : parents) {
            p->addChild(node);
        }

        return node;
    }

  bool unload()
  {
      if (loadCount <= 0)
          return false;
      --loadCount;
      if (loadCount > 0)
          return true;

      const char *ck = nullptr;
      if (!key.empty())
          ck = key.c_str();

      bool ok = false;
      if (handler)
      {
          if (handler->unloadFile)
          {
              ok = handler->unloadFile(url.str().c_str(), ck) == 0;
          }
         // if (node)
           //   node.release();
      }
      else if (reader)
      {
          ok = reader->unload(node);
      }
      else if (node)
      {
          //parent->removeChild(node);
          //node.release();

          ok = true;
      }

      while (node)
      {
          unsigned n = node->getNumParents();
          if (n == 0)
              break;
          node->getParent(n-1)->removeChild(node);
      }
      if (cover->debugLevel(3)) {
          if (node)
              std::cerr << "unload: node removed from all parents, refcount="
                        << node->referenceCount() << std::endl;
          else
              std::cerr << "unload: node is NULL" << std::endl;
      }
      node = nullptr;

      return ok;
  }
};

osg::Node *LoadedFile::load()
{
    if (node) {
        ++loadCount;
        return node;
    }

    const char *covise_key = nullptr;
    if (!key.empty())
        covise_key = key.c_str();

    auto adjustedFileName = url.str();
    auto &fb = filebrowser;

    osg::ref_ptr<osg::Group> fakeParent = new osg::Group;
    if (handler)
    {
        if (cover->debugLevel(3))
            fprintf(stderr, "coVRFileManager::loadFile(name=%s)   handler\n", url.str().c_str());
        if (handler->loadUrl)
        {
			if (handler->loadUrl(url, fakeParent, covise_key) < 0)
			{
				if (button)
					button->setState(false);
			}
        }
        else
        {
            if (fb)
            {
                std::string tmpFileName = fb->getFilename(adjustedFileName);
                if (tmpFileName == "")
                    tmpFileName = adjustedFileName;
                std::cerr << "fb: tmpFileName=" << tmpFileName << std::endl;

                if (handler->loadFile)
                    handler->loadFile(tmpFileName.c_str(), fakeParent, covise_key);
            }
            else
            {
                if (handler->loadFile)
                    handler->loadFile(adjustedFileName.c_str(), fakeParent, covise_key);
            }
        }
    }
    else if (reader)
    {
        //fprintf(stderr, "coVRFileManager::loadFile(name=%s)  reader\n", fileName);
        std::string filenameToLoad = adjustedFileName;

        if (fb)
        {
            filenameToLoad = fb->getFilename(adjustedFileName);
            if (filenameToLoad == "")
                filenameToLoad = adjustedFileName;
        }

        if (reader->canLoadParts())
        {
            if (cover->debugLevel(3))
                std::cerr << "coVRFileManager::loadFile info: loading parts" << std::endl;
            coVRFileManager::IOReadOperation op;
            op.filename = filenameToLoad;
            op.reader = reader;
            op.group = fakeParent;
            coVRFileManager::instance()->readOperations[reader->getIOHandlerName()].push_back(op);
        }
        else
        {
            if (cover->debugLevel(3))
                std::cerr << "coVRFileManager::loadFile info: loading full" << std::endl;
            reader->load(filenameToLoad, fakeParent);
        }
    }
    else
    {
        //fprintf(stderr, "coVRFileManager::loadFile(name=%s)   else\n", fileName);
        //(fileName,fileTypeString);
        //obj-Objects must not be rotated
       // don't run optimizer on STL and OBJ files

        std::string tmpFileName = adjustedFileName;
        if (fb)
        {
            tmpFileName = fb->getFilename(adjustedFileName);
        }
        node = osgDB::readNodeFile(tmpFileName.c_str(), coVRFileManager::instance()->options.get());
        if (node)
        {
            // OpenCOVER::instance()->databasePager->registerPagedLODs(node);
            node->setNodeMask(node->getNodeMask() & (~Isect::Intersection));
            if (cover->debugLevel(3))
                fprintf(stderr, "coVRFileManager::loadFile setting nodeMask of %s to %x\n", node->getName().c_str(), node->getNodeMask());
        }
        else
        {
            if (covise::coFile::exists(adjustedFileName.c_str()))
                std::cerr << "WARNING: Could not load file " << adjustedFileName << std::endl;
        }

        //VRViewer::instance()->Compile();
    }

    if (!node)
    {
        auto n = fakeParent->getNumChildren();
        if (n == 1)
        {
            node = fakeParent->getChild(0);
        }
        else if (n > 1)
        {
            osg::Group *g = new osg::Group();
            node = g;
            for (unsigned int i = 0; i < n; ++i)
            {
                g->addChild(fakeParent->getChild(i));
            }
        } 
    }

    if (node && node->getName() == "")
    {
        node->setName(url.str());
    }

    if (isRoot)
        coVRFileManager::instance()->m_loadingFile = nullptr;

    assert(loadCount == 0);
    if (node)
    {
        ++loadCount;
    }

    return node;
}

osg::Node *getNodeIfExists(const std::string &name, const std::string &path)
{
    try
    {
        if (fs::exists(path))
        {
            auto node = osgDB::readNodeFile(path);
            if (node)
                node->setName(name);
            else
            {
                std::cerr << "Error loading icon " << name << std::endl;
            }
            return node;
        }

    }
    catch (const std::exception&)
    {
        return nullptr;
    }
    return nullptr;
}

// load an icon file looks in covise/share/covise/icons/$LookAndFeel or covise/share/covise/icons
// returns NULL, if nothing found
osg::Node *coVRFileManager::loadIcon(const char *filename)
{
    static std::array<const char *, 4> suffixes = {"", ".osg", ".iv", ".obj"};

    static std::array<const char *, 2> rawPrefixes = {
        "share/covise/icons/osg/",
        "share/covise/icons/"};

    static std::array<std::string, rawPrefixes.size() + 1> prefixes = {""};
    static bool init = false;
    if(!init)
    {
        std::string look = coCoviseConfig::getEntry("COVER.LookAndFeel");
        for (size_t i = 0; i < rawPrefixes.size(); i++)
        {
            auto s = rawPrefixes[i] + (look.empty() ? look : look + "/");
            prefixes[i + 1] = getName(s.c_str());
        }
        init = true;
    }
    for(const auto &prefix : prefixes){
        for(const auto suffix : suffixes)
        {
            auto node = getNodeIfExists(filename, prefix + filename + suffix);
            if(node)
                return node;
        }
    }
    return nullptr;
}

// parmanently loads a texture, looks in covise/icons/$LookAndFeel or covise/icons for filename.rgb
// returns NULL, if nothing found, reuses textures that have already been loaded
osg::Texture2D *coVRFileManager::loadTexture(const char *texture)
{
    START("coVRFileManager::loadTexture");

    TextureMap::iterator it = textureList.find(texture);
    if (it != textureList.end())
    {
        if (it->second.get())
        {
            if (cover->debugLevel(4))
                std::cerr << "Reusing texture " << texture << std::endl;
            return it->second.get();
        }
    }
    const char *name = buildFileName(texture);
    if (name == NULL)
    {
        if (cover->debugLevel(2))
            std::cerr << "New texture " << texture << " - not found" << std::endl;
        return NULL;
    }
    else
    {
        if (cover->debugLevel(3))
            std::cerr << "New texture " << texture << std::endl;
    }

    osg::Texture2D *tex = new osg::Texture2D();
    osg::Image *image = osgDB::readImageFile(name);
    tex->setImage(image);
    textureList[texture] = tex;

    return tex;
}

const char *coVRFileManager::buildFileName(const char *texture)
{
    const char *name = getName(texture);
    if (name)
    {
        return name;
    }

    // If caller already provided an extension (e.g. .png/.jpg/.rgb) and a bare filename (no path),
    // first try share/covise/icons/texture/<filename>
    std::string look = coCoviseConfig::getEntry("COVER.LookAndFeel");
    char *fn = new char[strlen(texture) + strlen(look.c_str()) + 50];
    if (!look.empty())
    {
        sprintf(fn, "share/covise/icons/%s/%s", look.c_str(), texture);
        name = getName(fn);
        if (!name)
        {
            strcat(fn, ".rgb");
            name = getName(fn);
        }
    }

    if (name == NULL)
    {
        sprintf(fn, "share/covise/icons/%s", texture);
        name = getName(fn);
        if (!name)
        {
            strcat(fn, ".rgb");
            name = getName(fn);
        }
    }
    delete[] fn;

    return name;
}

bool coVRFileManager::fileExist(const char *fileName)
{
	try
	{
		return fs::exists(fileName);
	}
	catch (const std::exception&)
	{
		return false;
	}
	
}

bool coVRFileManager::fileExist(const std::string& fileName)
{
	return fileExist(fileName.c_str());
}

osg::Node *coVRFileManager::loadFile(const char *fileName, coTUIFileBrowserButton *fb, osg::Group *parent, const char *covise_key, bool isIcon)
{
    START("coVRFileManager::loadFile");
    if (!fileName || strcmp(fileName, "") == 0)
    {
        return nullptr;
    }
    std::string validFileName(fileName);
    if (!parent)
        parent = cover->getObjectsRoot();

	convertBackslash(validFileName);

    auto duplicate = m_files.find(validFileName);
    if (duplicate != m_files.end())
    {
        auto node = duplicate->second->load();
        duplicate->second->updateButton();
        parent->addChild(node);
        return node;
    }

    std::string key;
    if (fb)
    {
        //Store filename associated with corresponding fb instance
        key = validFileName;
        fileFBMap[key] = fb;
    }
	//url to local file
    Url url = Url::fromFileOrUrl(validFileName);
    if (!url.valid())
    {
        std::cerr << "failed to parse URL " << validFileName << std::endl;
        return  nullptr;
    }
    if (cover->debugLevel(3))
        std::cerr << "Loading " << url.str() << std::endl;

    std::string adjustedFileName;
    if (url.scheme() == "cover"|| url.scheme() == "opencover")
    {
        if (url.authority() == "plugin")
        {
            coVRPluginList::instance()->addPlugin(url.path().c_str()+1);
        }
        else if (url.authority() == "terrain")
        {
            coVRPlugin* plugin = coVRPluginList::instance()->addPlugin("GeoData");
            if (plugin)
            {
                std::string terrainFile = url.str();
                plugin->message(coVRPluginSupport::TO_ALL, PluginMessageTypes::LoadTerrain, terrainFile.size() + 1, terrainFile.c_str());
            }
            else
            {
                adjustedFileName = url.str();
            }
        }
        else if (url.authority() == "sky")
        {
            coVRPlugin *plugin = coVRPluginList::instance()->addPlugin("Sky");
            if (plugin)
            {
                std::string skyName = std::regex_replace(url.path(), std::regex("^[/\\\\]+"), "");
                plugin->message(coVRPluginSupport::TO_ALL, PluginMessageTypes::setSky, skyName.size() + 1, skyName.c_str());
            }
        }
        else if (url.authority() == "traffic")
        {
            coVRPlugin *plugin = coVRPluginList::instance()->addPlugin("Traffic");
            if (plugin)
            {
                std::string fileName = std::regex_replace(url.path(), std::regex("^[/\\\\]?"), "");
                plugin->message(coVRPluginSupport::TO_ALL, PluginMessageTypes::TrafficLoadSimulation, fileName.size() + 1, fileName.c_str());
            }
        }
        return nullptr;
    }
    else if (url.scheme() == "file")
    {
        adjustedFileName = url.path();
        if (cover->debugLevel(3))
            std::cerr << " New filename: " << adjustedFileName << std::endl;
    }
    else
    {
        adjustedFileName = url.str();
    }


    bool isRoot = m_loadingFile==nullptr;
    ui::Button *button = nullptr;
    LoadedFile *fe = nullptr;
    
    if (!isIcon)
    {
        if (cover && isRoot)
        {
            std::string relPath(adjustedFileName);
            makeRelativeToSharedDataLink(relPath);
            button = new ui::Button(m_fileGroup, "File" + reduceToAlphanumeric(relPath) + std::to_string(uniqueNumber));
            uniqueNumber++;
        }
        fe = new LoadedFile(url, button, isRoot);
        if (isRoot)
        {
            // if file is not shared, add it to the shared filePaths list
            fileOwnerList v = m_sharedFiles;
            std::string pathIdentifier(adjustedFileName);
            makeRelativeToSharedDataLink(pathIdentifier);
            bool found = false;
            for (auto p : v)
            {
                if (p.first == pathIdentifier)
                {
                    found = true;
                    break;
                }
            }

            if (!found)
            {
                v.push_back(fileOwner(pathIdentifier, coVRCommunication::instance()->getID()));
                m_sharedFiles = v;
            }
        }
        if (covise_key)
            fe->key = covise_key;
        fe->filebrowser = fb;
        if (!OpenCOVER::instance()->visPlugin() && !m_settings && fe->url.valid() && fe->url.isLocal())
        {
            std::cerr << "Sidecar file for " << fe->url.str() << std::endl;
            m_settings = std::make_unique<SidecarConfigBridge>(fe->url.str(), coVRMSController::instance()->isMaster());
            cover->m_config.setWorkspaceBridge(m_settings.get());
            m_mainFile = fe->url.str();
        }

        OpenCOVER::instance()->hud->setText2("loading");

#ifdef WIN32
        std::string utf8_filename = boost::locale::conv::to_utf<char>(validFileName, "ISO-8859-1");
#else
        std::string utf8_filename = validFileName;
#endif
        OpenCOVER::instance()->hud->setText3(utf8_filename);
        OpenCOVER::instance()->hud->redraw();

        if (isRoot)
        {
            m_loadingFile = fe;

            if (viewPointFile == "" && url.isLocal())
            {
                const char *ext = strchr(url.path().c_str(), '.');
                if (ext)
                {
                    viewPointFile = validFileName;
                    std::string::size_type pos = viewPointFile.find_last_of('.');
                    viewPointFile = viewPointFile.substr(0, pos);
                    viewPointFile += ".vwp";
                }
            }
        }
    }
    if (!fe)
    {
        fe = new LoadedFile(url, button, isRoot);
    }
    /// read the 1st line of file and try to guess the type
    std::string fileTypeString = findFileExt(url);
    const FileHandler *handler = findFileHandler(url.path().c_str());
    coVRIOReader *reader = findIOHandler(adjustedFileName.c_str());
    if (!handler && !fileTypeString.empty())
        handler = findFileHandler(fileTypeString.c_str());
	//vrml will remote fetch missing files itself
	std::string xt = url.extension();

    if (!handler && fileTypeString == "vwp")
    {
        coVRPluginList::instance()->addPlugin("ViewPoint");
        if (viewPointFile == "")
            viewPointFile = validFileName;
        grmsg::coGRSetViewpointFile msg(validFileName.c_str(), 0);
        cover->guiToRenderMsg(msg);
        return nullptr;
    }

    std::vector<std::string> vrmlExtentions{"x3dv", "wrl", "wrz"};
    const char *ive = ".ive";
	std::string lowXt(xt);
	std::transform(xt.begin(), xt.end(), lowXt.begin(), ::tolower);
    auto urlStr = url.str();
	std::transform(urlStr.begin(), urlStr.end(), urlStr.begin(), ::tolower);

	bool isVRML = false;
	for (auto ext : vrmlExtentions)
	{
        size_t extlen = ext.size() + strlen(ive);
		if (("." + ext) == lowXt ||(urlStr.size()> extlen) && (urlStr.substr(urlStr.size() - extlen) == ext + ive))
		{
			isVRML = true;
			break;
		}
    }
    
    if (!isVRML)
    {
        std::string filename = findOrGetFile(adjustedFileName);
        if (filename.length() == 0)
        {
            delete fe;
            return nullptr;
        }
        if (fe)
        {
            fe->url = Url::fromFileOrUrl(filename);
        }

	}
    fe->handler = handler;
    fe->reader = reader;
    
	if (fe->button)
	{
		fe->button->setShared(true);
		fe->button->setState(true);
	}

    auto node = fe->load();
    fe->updateButton();
    if (node != NULL)
    {
        fe->filebrowser = nullptr;

        parent->addChild(node);

        if (isRoot && !isIcon) {
            m_files[validFileName] = fe;

            m_lastFile = fe;

            VRRegisterSceneGraph::instance()->registerNode(node,
                                                           parent->getName());
        }
    }

    if (isRoot)
    {
        //VRViewer::instance()->forceCompile();
  
		if (node)
            OpenCOVER::instance()->hud->setText2("done loading");
        else
            OpenCOVER::instance()->hud->setText2("failed to load");
        OpenCOVER::instance()->hud->redraw();
    }
    else
    {
        delete fe;
    }

    this->fileFBMap.erase(key);
    return node;
}

osg::Node *coVRFileManager::replaceFile(const char *fileName, coTUIFileBrowserButton *fb, osg::Group *parent, const char *covise_key)
{
    return loadFile(fileName, fb, parent, covise_key, false);
}

struct Magic
{
    const char *text;
    const char *format;
};

static const int numMagic = 4;
static Magic magic[numMagic] = {
    { "VRML V1.", "iv" },
    { "INVENTOR", "iv" },
    { "#VRML V2", "wrl" },
    { "#X3D V3", "wrl" }
};

std::string coVRFileManager::findFileExt(const Url &url)
{
    if (url.scheme() == "file")
    {
        const char *filename = url.path().c_str();
        FILE *infile = fopen(filename, "r");
        if (infile)
        {

            char inbuffer[128], upcase[128];
            if (fgets(inbuffer, 128, infile) == NULL)
            {
                if (cover->debugLevel(3))
                    std::cerr << "coVRFileManager::findFileExt: fgets failed" << std::endl;
            }

            fclose(infile);

#ifdef VERBOSE
            cerr << " #### filename='" << filename
                 << "'   header='" << inbuffer
                 << "'" << endl;
#endif

            inbuffer[127] = '\0';
            char *iPtr = inbuffer;
            char *oPtr = upcase;

            while (*iPtr)
            {
                if (*iPtr >= 'a' && *iPtr <= 'z')
                    *oPtr = *iPtr - 'a' + 'A';
                else
                    *oPtr = *iPtr;
                iPtr++;
                oPtr++;
            }
            *oPtr = '\0';
            //cerr << upcase << endl;

            for (int i = 0; i < numMagic; i++)
            {
                if (strstr(upcase, magic[i].text))
                {
#ifdef VERBOSE
                    cerr << "Identified file " << filename
                         << " as " << magic[i].format << endl;
#endif
                    return magic[i].format;
                }
            }
        }
    }
    const auto &path = url.path();
    /* look for final "." in filename */
    const char *ext = strchr(path.c_str(), '.');
    /* no dot, assume it's just the extension */
    if (ext == NULL)
        return std::string();
    else
        /* advance "ext" past the period character */
        ++ext;
    // get rid of uppercase/lowercase endings
    while (ext)
    {
        // VRML
        if (0 == strcasecmp(ext, "vrml"))
            return "wrl";
        if (0 == strcasecmp(ext, "wrl"))
            return "wrl";
        if (0 == strcasecmp(ext, "wrl.gz"))
            return "wrl";
        if (0 == strcasecmp(ext, "wrz"))
            return "wrl";

        // X3DV
        if (0 == strcasecmp(ext, "x3dv"))
            return "wrl";
        if (0 == strcasecmp(ext, "x3dv.gz"))
            return "wrl";
        if (0 == strcasecmp(ext, ".x3dvz"))
            return "wrl";

        // volume data
        if (0 == strcasecmp(ext, "avf"))
            return "avf";
        if (0 == strcasecmp(ext, "xvf"))
            return "xvf";
        if (0 == strcasecmp(ext, "rvf"))
            return "rvf";

        // others
        if (0 == strcasecmp(ext, "iv"))
            return "iv";
        if (0 == strcasecmp(ext, "ive"))
            return "ive";
        if (0 == strcasecmp(ext, "osg"))
            return "osg";
        if (0 == strcasecmp(ext, "obj"))
            return "obj";
        if (0 == strcasecmp(ext, "jt"))
            return "jt";

        const char *newext = strchr(ext, '.');
        if (newext == NULL)
            return ext;
        else
            ext = newext + 1;
    }
    return ext;
}

void coVRFileManager::reloadFile()
{
    START("coVRFileManager::reloadFile");
    if (m_lastFile)
    {
        std::cerr << "reloading " << m_lastFile->url << std::endl;
        m_loadingFile = m_lastFile;
        m_lastFile->reload();
        m_loadingFile = nullptr;
    }
    else
    {
        std::cerr << "nothing to reload" << std::endl;
    }
}

void coVRFileManager::unloadFile(const char *file)
{
    START("coVRFileManager::unloadFile");
    if (file)
    {
        //std::cerr << "coVRFileManager::unloadFile: file=" << file << std::endl;
        std::string validFileName(file);
        convertBackslash(validFileName);
        auto it = m_files.find(validFileName);
        if (it == m_files.end())
        {
            std::cerr << validFileName << " not loaded" << std::endl;
            return;
        }

        auto &fe = it->second;
        //VRRegisterSceneGraph::instance()->unregisterNode(fe->node, parent->getName());
        if (!fe->parents.empty())
        {
            fe->setVisible(true); // otherwise invalid parent nodes would stick around
            if (fe->button)
                fe->button->setState(true);
        }

        if (!fe->unload())
            std::cerr << "unloading " << fe->url << " failed" << std::endl;
        fe->updateButton();

        //std::cerr << "unloaded " << fe->url << ": #instances=" << fe->numInstances() << std::endl;

        if (fe->numInstances() == 0)
        {
            if (m_lastFile == fe)
                m_lastFile = nullptr;
            delete fe;
            m_files.erase(it);
        }
    }
    else
    {
        m_lastFile = nullptr;
        for (auto &fe: m_files)
        {
            while (fe.second->unload())
                ;
            fe.second->updateButton();
            delete fe.second;
        }
        m_files.clear();
    }

    if (m_files.empty())
    {
        if (m_settings)
        {
            // flush the per-model config to disk BEFORE dropping the bridge;
            // the destructor-based save would only run at process exit (and
            // not at all when the bridge is destroyed mid-session)
            m_settings->save();
            cover->m_config.removeWorkspaceBridge(m_settings.get());
            m_settings.reset();
            m_mainFile.clear();
        }
    }
}

coVRFileManager *coVRFileManager::instance()
{
    if (!s_instance)
        s_instance = new coVRFileManager;
    return s_instance;
}

bool coVRFileManager::flushSidecar()
{
    if (!m_settings)
        return false;
    m_settings->save();
    return true;
}

class coReadFileCallback : public osgDB::Registry::ReadFileCallback
{
public:
    virtual osgDB::ReaderWriter::ReadResult readNode(const std::string &fileName, const osgDB::ReaderWriter::Options *options)
    {
        //std::cout << "before readNode" << std::endl;
        // note when calling the Registry to do the read you have to call readNodeImplementation NOT readNode, as this will
        // cause on infinite recusive loop.
        osgDB::ReaderWriter::ReadResult result = osgDB::Registry::instance()->readNodeImplementation(fileName, options);
        //std::cout << "after readNode" << std::endl;
        if (result.getNode())
        {
            if (result.getNode()->getName().length() == 0)
            {
                result.getNode()->setName(fileName);
            }
        }
        return result;
    }
};
osg::ref_ptr<coReadFileCallback> rfcb;


coVRFileManager::coVRFileManager()
    : fileHandlerList()
    , m_sharedFiles("coVRFileManager_filePaths", fileOwnerList(), vrb::ALWAYS_SHARE)
    , remoteFetchPathTmp((fs::temp_directory_path() / ("remoteFetch_" + covise::Host::getUsername())).string())
    , m_supportedOsgExtentions(detail::getSupportedOsgExtentions())
    , m_supportedWriteExtentions(detail::getWriteFilterList(m_supportedOsgExtentions))
{
    START("coVRFileManager::coVRFileManager");
    /// path for the viewpoint file: initialized by 1st param() call
    assert(!s_instance);
    getSharedDataPath();
	//register my files with my ID
	coVRCommunication::instance()->subscribeNotification(coVRCommunication::Notification::Connected, [this]() {
		fileOwnerList files = m_sharedFiles.value();
		auto path = files.begin();
		while (path != files.end())
		{
			path->second = coVRCommunication::instance()->getID();
			++path;
		}
		m_sharedFiles = files;
    });
    if (cover) {
        m_owner.reset(new ui::Owner("FileManager", cover->ui));

        m_fileOpen = new ui::FileBrowser("OpenFile", m_owner.get());
        m_fileOpen->setText("Open");
        
        if(cover->fileMenu)
        {
          cover->fileMenu->add(m_fileOpen);
          m_fileOpen->setCallback([this](const std::string &file){
                  loadFile(file.c_str());
          });
          m_sharedFiles.setUpdateFunction([this](void) {loadPartnerFiles(); });
          m_fileGroup = new ui::Group("LoadedFiles", m_owner.get());
          m_fileGroup->setText("Files");
          cover->fileMenu->add(m_fileGroup);
  
          auto fileReload = new ui::Action("ReloadFile", m_owner.get());
          cover->fileMenu->add(fileReload);
          fileReload->setText("Reload file");
          fileReload->setCallback([this](){
                  reloadFile();
          });

          auto fileSave = new ui::FileBrowser("SaveFile", m_owner.get(), true);
          fileSave->setText("Save");
          fileSave->setFilter(getWriteFilterList());
          cover->fileMenu->add(fileSave);
          fileSave->setCallback([this](const std::string &file){
                  if (coVRMSController::instance()->isMaster())
                  VRSceneGraph::instance()->saveScenegraph(file);
          });

          cover->getUpdateManager()->add(this);
		  coVRCommunication::instance()->initVrbFileMenu();
        }
    }

    osgDB::Registry::instance()->addFileExtensionAlias("gml", "citygml");
    osgDB::Registry::instance()->addFileExtensionAlias("3mxb", "3mx");
    rfcb = new coReadFileCallback;
    osgDB::Registry::instance()->setReadFileCallback(rfcb);
    updateSupportedFormats();
    options = new osgDB::ReaderWriter::Options;
    options->setOptionString(coCoviseConfig::getEntry("options", "COVER.File"));
    osgDB::Registry::instance()->setOptions(options);
    remoteFetchHashPrefix = coCoviseConfig::isOn("hash", "System.VRB.RemoteFetch", true, nullptr);
    if (OpenCOVER::instance() && OpenCOVER::instance()->useVistle())
    {
	remoteFetchEnabled = false;
    }
    else
    {
	remoteFetchEnabled = coCoviseConfig::isOn("value", "System.VRB.RemoteFetch", false, nullptr);
    }
    std::string path = coCoviseConfig::getEntry("path", "System.VRB.RemoteFetch");
    path = resolveEnvs(path);
    fs::path p{path};
    if (path.empty())
        p = fs::temp_directory_path() / covise::Host::getUsername() / "cover";

    remoteFetchPath = p.string();
    std::cerr << "remotefech path = " << remoteFetchPath << std::endl;
    if(remoteFetchEnabled)
        checkRemoteFetchDirShared();
    //clear tmp dir to ensure same state on all slaves
    if(fs::exists(remoteFetchPathTmp)) 
        fs::remove_all(remoteFetchPathTmp);
}

void coVRFileManager::createRemoteFetchDir()
{
if (!remoteFetchDirExists)
{
    try
    {
        if(!fs::exists(remoteFetchPath))
            fs::create_directories(remoteFetchPath);
        remoteFetchDirExists = true;
    }
    catch (const fs::filesystem_error &e)
    {
        std::cerr << "Could not create directory: " << remoteFetchPath << " : " << e.what() << std::endl;
    }
}

}
coVRFileManager::~coVRFileManager()
{
    START("coVRFileManager::~coVRFileManager");
    if (cover->debugLevel(2))
        fprintf(stderr, "delete coVRFileManager\n");

#if 0
    for (auto &f: m_files)
    {
        delete f.second;
    }
    m_files.clear();
#endif

    cover->getUpdateManager()->remove(this);

    s_instance = NULL;
}

//=====================================================================
//
//=====================================================================
const char *coVRFileManager::getName(const char *file)
{
    START("coVRFileManager::getName");
    static char *buf = NULL;
    static int buflen = 0;

    if (file == NULL)
        return NULL;
    else if (file[0] == '\0')
        return NULL;

    if ((buf == NULL) || (buflen < (int)(strlen(file) + 20)))
    {
        buflen = strlen(file) + 100;
        delete[] buf;
        buf = new char[buflen];
    }
    sprintf(buf, "%s", file);
    FILE *fp = ::fopen(buf, "r");
    if (fp != NULL)
    {
        fclose(fp);
        return buf;
    }

    char *covisepath = getenv("COVISE_PATH");
    if (!covisepath)
    {
        if (cover->debugLevel(3))
            cerr << "ERROR: COVISE_PATH not defined\n";
        return NULL;
    }
    osgDB::Registry::instance()->getOptions()->setDatabasePath(std::string(covisepath)+"/share/covise");
    if ((buf == NULL) || (buflen < (int)(strlen(covisepath) + strlen(file) + 20)))
    {
        buflen = strlen(covisepath) + strlen(file) + 100;
        delete[] buf;
        buf = new char[buflen];
    }
    char *coPath = new char[strlen(covisepath) + 1];
    strcpy(coPath, covisepath);
#ifdef _WIN32
    char *dirname = strtok(coPath, ";");
#else
    char *dirname = strtok(coPath, ":");
#endif
    while (dirname != NULL)
    {
        sprintf(buf, "%s/%s", dirname, file);
        boost::filesystem::path p(buf);
        if(boost::filesystem::exists(p))
        {
            delete[] coPath;
            return buf;
        }
#if 0
        for (int i = strlen(dirname) - 2; i > 0; i--)
        {
            if (dirname[i] == '/')
            {
                dirname[i] = '\0';
                break;
            }
            else if (dirname[i] == '\\')
            {
                dirname[i] = '\0';
                break;
            }
        }
        sprintf(buf, "%s/%s", dirname, file);
        fp = ::fopen(buf, "r");
        if (fp != NULL)
        {
            fclose(fp);
            delete[] coPath;
            return buf;
        }
#endif
#ifdef _WIN32
        dirname = strtok(NULL, ";");
#else
        dirname = strtok(NULL, ":");
#endif
    }
    delete[] coPath;
    buf[0] = '\0';
    return NULL;
}

bool coVRFileManager::makeRelativeToSharedDataLink(std::string & fileName)
{
    try
    {
        if (fs::exists(fileName))
        {
            return makeRelativePath(fileName, m_sharedDataLink);
        }
    }
    catch(fs::filesystem_error)
    {
        return false;
    }
	return false;
	
}

bool coVRFileManager::isInTmpDir(const std::string& fileName)
{
	std::string f(fileName);
	return makeRelativePath(f, fs::temp_directory_path().string());
}

bool coVRFileManager::isInSharedDir(const std::string& fileName)
{
	std::string f(fileName);
    return (remoteFetchPathShared && makeRelativePath(f, remoteFetchPath)) || isInTmpDir(fileName);
}

void coVRFileManager::checkRemoteFetchDirShared()
{
    auto testFile = remoteFetchPath + "/coviseSharedFileSystemTest";
    coVRMSController *ms = coVRMSController::instance();
    createRemoteFetchDir();
    if (ms->isMaster())
        std::fstream s(testFile, std::ios_base::out);
    remoteFetchPathShared = true;
    if (ms->isSlave())
    {
        bool shared;
        try
        {
            shared = fs::exists(testFile);
        }
        catch (fs::filesystem_error)
        {
            shared = false;
        }
        ms->sendMaster(&shared, sizeof(bool));
    }
    else if(ms->getNumSlaves() > 0)
    {
        coVRMSController::SlaveData sd(sizeof(bool));
        ms->readSlaves(&sd);
        bool allSame = true;
        for (size_t i = 1; i < sd.data.size(); i++)
        {
            if(*(bool*)sd.data[i-1] != *(bool*)sd.data[i])
            {
                allSame = false;
                break;
            }
        }
        if(!allSame)
        {
            remoteFetchEnabled = false;
            std::cerr << "remote fetch dir " << remoteFetchPath << " is shared with some slaves but not all." << std::endl <<
            "This is not supported and remote fetch is turned off " << std::endl;
        }else
        {
            remoteFetchPathShared = *(bool *)sd.data[0];
        }
    }
    remoteFetchEnabled = ms->syncBool(remoteFetchEnabled);
    remoteFetchPathShared = ms->syncBool(remoteFetchPathShared);
    if(ms->isMaster())
        fs::remove(testFile);
}

bool coVRFileManager::makeRelativePath(std::string& fileName,  const std::string& basePath)
{
  if(basePath.empty())
      return true;
  auto fn = fs::relative(fs::path(fileName), fs::path(basePath)).string();
  if(fn.size() > 3 || (fn[0] == '.' && fn[1] == '.'))
    return false;
  fileName = fn;
  return true;
}

void coVRFileManager::fetchObjMaterials(const std::string & localPath, const std::string &remotePath, int fileOwner)
{
    if (fs::path(localPath).extension().string() == ".obj" )
    {
        auto f = fstream(localPath);
        if(!f.is_open())
        {
            std::cerr << "fetchObjMaterials: failed to open file  " << localPath << std::endl;
            return;
        }
        std::string line;
        while (std::getline(f, line))
        {
            std::istringstream iss(line);
            std::string keyword;
            iss >> keyword;
            if (keyword != "mtllib")
                continue;
            while(!iss.eof())
            {
                std::string mat;
                iss >> mat;
                if(mat[0] == '/' || remotePath.find('/') == std::string::npos)//absolute path
                    remoteFetch(mat, fileOwner);
                else if(remotePath.find('/') != std::string::npos){
                    auto dir = remotePath.substr(0, remotePath.find_last_of('/') + 1);
                    remoteFetch(dir + mat, fileOwner);
                }
            }

        }

    }
}

std::string getRemoteFetchHashPrefix(const std::string& filePath, bool doSth)
{
    return doSth ? std::to_string(std::hash<std::string>{}(fs::path{filePath}.parent_path().string())) + "/" : "";
}

std::string coVRFileManager::findFile(const std::string &fileName)
{
    if(fileName.empty())
        return "";
    const std::array<fs::path, 6> searchLocations = {
        fs::path(fs::path{fileName}),
        fs::path(fs::current_path() / fileName),
        fs::path(fs::path{m_sharedDataLink} / fileName),
        fs::path(fs::path{remoteFetchPath} /  getRemoteFetchHashPrefix(fileName, remoteFetchHashPrefix) / getFileName(fileName)),
        fs::path(fs::path{remoteFetchPathTmp} /  getRemoteFetchHashPrefix(fileName, remoteFetchHashPrefix) / getFileName(fileName)),
    };
    for(const auto &p : searchLocations)
    {
        try
        {
            if (fs::exists(p))
            {
                return p.string();
            }
        }
        catch (fs::filesystem_error)
        {
            return "";
        }
    }
    return "";
};

std::string coVRFileManager::findOrGetFile(const std::string& filePath,  int where)
{

    auto localPath = findFile(filePath);
    coVRMSController *ms = coVRMSController::instance();

    assert(ms->syncBool(localPath.empty()) == (localPath.empty()) && "findOrGetFileSyncError");

    if (localPath.empty())
    {
        if(filePath.rfind("http", 0) != std::string::npos|| filePath.rfind("https", 0)!= std::string::npos)
        {
            return httpFetch(filePath);
        }
        else if (remoteFetchEnabled && cover->isVRBconnected())  
        {
            int fileOwner = where == 0 ? guessFileOwner(filePath) : where;
            auto path = remoteFetch(filePath, fileOwner);
            if (fileExist(path))
            {
                fetchObjMaterials(path, filePath, fileOwner);
            }
            return path;
        }
    }
	return localPath;
}

std::string coVRFileManager::getFontFile(const char *fontname)
{
    const std::string fallback("NotoSans-Regular.ttf");
    const std::string fontpath("share/covise/fonts/");

    if (fontname)
    {
        const char *name = getName(fontname);
        if (name)
            return name;
        name = getName((fontpath + fontname).c_str());
        if (name)
            return name;
    }

    if (m_defaultFontFile.empty()) {
        std::string fontFile = coCoviseConfig::getEntry("value", "COVER.Font", fontpath + fallback);
        if (const char *name = getName(fontFile.c_str())) {
            m_defaultFontFile = name;
        } else if (const char *name = getName((fontpath + fallback).c_str())) {
            m_defaultFontFile = name;
        }
    }

    return m_defaultFontFile;
}

osg::ref_ptr<osgText::Font> coVRFileManager::loadFont(const char *fontname)
{
    osg::ref_ptr<osgText::Font> font;
    font = osgText::readRefFontFile(getFontFile(fontname));
    if (font == NULL)
    {
        font = osgText::readRefFontFile(getFontFile(NULL));
    }
    return font;
}

int coVRFileManager::coLoadFontDefaultStyle()
{

    return 0;
}

void coVRFileManager::updateSupportedFormats()
{
    struct FilterList
    {
        std::string description;
        std::set<std::string> extensions;
        std::string filter() const
        {
            std::string f = description + " (";
            bool first = true;
            for (const auto &ext: extensions)
            {
                if (!first)
                    f += " ";
                first = false;
                if (ext.empty())
                    f += "*";
                else
                    f += "*." + ext;
            }
            f += ")";
            return f;
        }

        bool operator<(const FilterList &o) const
        {
            return std::lexicographical_compare(description.begin(), description.end(), o.description.begin(),
                                                o.description.end(),
                                                [](auto l, auto r) { return std::tolower(l) < std::tolower(r); });
        }
    };

    std::deque<FilterList> filterLists;

    std::set<std::string> extensions;

    // configured filetypes
    opencover::config::File filetypes("filetypes");
    const auto plugins = filetypes.entries("plugin");
    for (const auto &plugin: plugins)
    {
        auto exts = filetypes.array<std::string>("plugin", plugin)->value();
        std::copy(exts.begin(), exts.end(), std::inserter(extensions, extensions.end()));
        filterLists.push_back({plugin + " Files", std::set<std::string>(exts.begin(), exts.end())});
    }

    // add what's missing from currently loaded plugins
    for (FileHandlerList::iterator it = fileHandlerList.begin();
         it != fileHandlerList.end();
         ++it)
    {
        std::string e = (*it)->extension;
        if (extensions.find(e) != extensions.end())
            continue;

        filterLists.push_back({e + " Files", std::set<std::string>({e})});
    }

    // only show plugins for popular extensions, but with all of their supported types
    auto popularExtensions = filetypes.array<std::string>("osg", "extensions")->value();
    std::map<std::string, std::vector<std::string>> popularPlugins;
    for (const auto &ext : popularExtensions)
    {
        for(const auto &[plugin, exts] : m_supportedOsgExtentions)
        {
            if(std::find(exts.begin(), exts.end(), ext) != exts.end())
            {
                //remove reader/writer from plugin name
                const std::array<std::string, 3> toRemove = { "reader/writer", "reader", "writer" };
                std::string pluginName = plugin;
                auto pluginNameLower = pluginName;
                std::transform(pluginNameLower.begin(), pluginNameLower.end(), pluginNameLower.begin(), ::tolower);
                for (const auto &rem : toRemove)
                {
                    size_t pos = pluginNameLower.find(rem);
                    if (pos != std::string::npos)
                    {
                        pluginName.erase(pos, rem.length());
                        pluginNameLower.erase(pos, rem.length());
                    }
                }
                popularPlugins[pluginName] = exts;
            }
        }
    }

    // build filter string
    for(const auto &[plugin, exts] : popularPlugins)
    {
        filterLists.push_back({plugin + " Files", std::set<std::string>(exts.begin(), exts.end())});
    }

    filterLists.push_back({"Viewpoints", std::set<std::string>({"vwp"})});


    std::sort(filterLists.begin(), filterLists.end());
    filterLists.push_back({"All Files", std::set<std::string>({""})});

    auto commonExtensions = filetypes.array<std::string>("common", "extensions")->value();
    filterLists.push_front({"Common Files", {commonExtensions.begin(), commonExtensions.end()}});

    m_supportedReadExtentions.clear();
    for (const auto &fl: filterLists)
    {
        if (!m_supportedReadExtentions.empty())
            m_supportedReadExtentions += ";;";
        m_supportedReadExtentions += fl.filter();
    }

    if(m_fileOpen)
        m_fileOpen->setFilter(getFilterList());
}

const std::string &coVRFileManager::getFilterList() const
{
    return m_supportedReadExtentions;
}

const std::string &coVRFileManager::getWriteFilterList() const
{
    return m_supportedWriteExtentions;
}


const FileHandler *coVRFileManager::getFileHandler(const char *extension)
{
    for (FileHandlerList::iterator it = fileHandlerList.begin();
         it != fileHandlerList.end();
         ++it)
    {
        if (!strcasecmp(extension, (*it)->extension))
            return *it;
    }

    return NULL;
}

const FileHandler *coVRFileManager::findFileHandler(const char *pathname)
{
    std::vector<const char *> extensions;
    if (const char *p = strrchr(pathname, '/'))
    {
        extensions.push_back(p+1);
    }
    else
    {
        extensions.push_back(pathname);
    }
    for (const char *p = strchr(pathname, '.'); p; p = strchr(p, '.'))
    {
        ++p;
        const char *extension = p;
        extensions.push_back(extension);
    }

    opencover::config::File filetypes("filetypes");
    const auto plugins = filetypes.entries("plugin");

    for (auto extension: extensions)
    {
        std::string lowerext(extension);
        std::transform(lowerext.begin(), lowerext.end(), lowerext.begin(), ::tolower);

        for (FileHandlerList::iterator it = fileHandlerList.begin();
                it != fileHandlerList.end();
                ++it)
        {
            if (lowerext == (*it)->extension)
                return *it;
        }

        for (const auto &plugin: plugins)
        {
            auto exts = filetypes.array<std::string>("plugin", plugin)->value();
            auto it = std::find(exts.begin(), exts.end(), lowerext);
            if (it != exts.end())
            {
                coVRPluginList::instance()->addPlugin(plugin.c_str());
                for (FileHandlerList::iterator it = fileHandlerList.begin(); it != fileHandlerList.end(); ++it)
                {
                    if (!strcasecmp(extension, (*it)->extension))
                    {
                        if (cover->debugLevel(2))
                            fprintf(stderr, "coVRFileManager::findFileHandler(extension=%s), using plugin %s\n",
                                    extension, plugin.c_str());
                        return *it;
                    }
                }
            }
        }
    }

    return NULL;
}

coVRIOReader *coVRFileManager::findIOHandler(const char *pathname)
{
    coVRIOReader *best = NULL;
    size_t maxmatch = 0;
    const std::string file(pathname);

    for (IOReaderList::iterator it = ioReaderList.begin();
         it != ioReaderList.end(); ++it)
    {
        typedef std::list<std::string> ExtList;
        const ExtList &extlist = (*it)->getSupportedReadFileExtensions();
        for (ExtList::const_iterator it2 = extlist.begin();
                it2 != extlist.end();
                ++it2)
        {
            const std::string &ext = *it2;
            if (ext.length() > file.length())
                continue;
            if (std::equal(ext.rbegin(), ext.rend(), file.rbegin()))
            {
                if (ext.length() > maxmatch)
                {
                    maxmatch = ext.length();
                    best = *it;
                }
            }

        }
    }
    return best;
}

int coVRFileManager::registerFileHandler(const FileHandler *handler)
{
    if (getFileHandler(handler->extension))
        return -1;

    fileHandlerList.push_back(handler);
    updateSupportedFormats();
    return 0;
}

int coVRFileManager::registerFileHandler(coVRIOReader *handler)
{
    //if(getFileHandler(handler->extension))
    //   return -1;

    if (cover->debugLevel(3))
        std::cerr << "coVRFileManager::registerFileHandler info: registering " << handler->getIOHandlerName() << std::endl;

    this->ioReaderList.push_back(handler);
    return 0;
}

int coVRFileManager::unregisterFileHandler(const FileHandler *handler)
{
    if (!handler || !handler->extension)
        return -1;

    for (FileHandlerList::iterator it = fileHandlerList.begin();
         it != fileHandlerList.end();
         ++it)
    {
        if (strcmp(handler->extension, (*it)->extension) == 0)
        {
            const FileHandler *p = *it;
            if (p->loadFile == handler->loadFile
                && p->unloadFile == handler->unloadFile)
            {
                for (auto it = m_files.begin(), next = it; it != m_files.end(); it = next)
                {
                    auto &fe = it->second;
                    if (m_lastFile == fe)
                        m_lastFile = nullptr;
                    if (fe->handler == p)
                    {
                        while (fe->unload())
                            ;
                        fe->updateButton();
                        delete fe;
                        next = m_files.erase(it);
                    }
                    next = it;
                    ++next;
                }

                fileHandlerList.erase(it);
                updateSupportedFormats();

                return 0;
            }
        }
    }
    return -1;
}

int coVRFileManager::unregisterFileHandler(coVRIOReader *handler)
{
    if (handler == 0)
        return -1;

    if (cover->debugLevel(3))
        std::cerr << "coVRFileManager::unregisterFileHandler info: unregistering " << handler->getIOHandlerName() << std::endl;

    for (IOReaderList::iterator it = ioReaderList.begin();
         it != ioReaderList.end(); ++it)
    {
        if (*it == handler)
        {
            ioReaderList.erase(it);
            return 0;
        }
    }
    return -1;
}

coTUIFileBrowserButton *coVRFileManager::getMatchingFileBrowserInstance(std::string keyFileName)
{
    coTUIFileBrowserButton *fbo = NULL;
    std::map<string, coTUIFileBrowserButton *>::iterator itr = this->fileFBMap.find(keyFileName);

    if (itr != this->fileFBMap.end())
        fbo = itr->second;
    else
    {
        if (this->IsDefFBSet())
            fbo = this->mDefaultFB;
        else
            fbo = NULL;
    }

    return fbo;
}

bool coVRFileManager::IsDefFBSet()
{
    if (this->mDefaultFB)
        return true;
    else
        return false;
}

void coVRFileManager::SetDefaultFB(coTUIFileBrowserButton *fb)
{
    this->mDefaultFB = fb;
}

void coVRFileManager::setViewPointFile(const std::string &file)
{
    viewPointFile = file;
}

std::string coVRFileManager::getViewPointFile()
{
    return viewPointFile;
}

bool coVRFileManager::update()
{
    for (ReadOperations::iterator op = this->readOperations.begin(); op != this->readOperations.end(); ++op)
    {
        std::string reader = op->first;
        if (this->readOperations[reader].empty())
        {
            this->readOperations.erase(op);
            continue;
        }

        IOReadOperation readOperation = this->readOperations[reader].front();

        coVRIOReader::IOStatus status = readOperation.reader->loadPart(readOperation.filename, readOperation.group);

        if (status == coVRIOReader::Finished)
        {
            if (cover->debugLevel(3))
                std::cerr << "coVRFileManager::update info: finished loading " << readOperation.filename << std::endl;
            readOperations[reader].pop_front();
        }
        else if (status == coVRIOReader::Failed)
        {
            if (cover->debugLevel(3))
                std::cerr << "coVRFileManager::update info: failed loading " << readOperation.filename << std::endl;
            readOperations[reader].pop_front();
        }
        else
        {
            if (cover->debugLevel(3))
                std::cerr << "coVRFileManager::update info: loading " << readOperation.filename << " (" << readOperation.reader->getIOProgress() << ")" << std::endl;
        }
    }
    return true;
}

void coVRFileManager::loadPartnerFiles()
{
    //load and unload existing files
    std::set<std::string> alreadyLoadedFiles;
    for (auto myFile : m_files)
    {
        auto shortPath = myFile.first;
		auto fileName = getFileName(shortPath);
        makeRelativeToSharedDataLink(shortPath);
        alreadyLoadedFiles.insert(fileName);
		bool found = false;
		for (auto p : m_sharedFiles.value())
		{
			auto pFileName = getFileName(p.first);
			if (pFileName == fileName)
			{
				//myFile.second->load();
				found = true;
				break;
			}
		}
		if (!found)
		{
			//unloadFile(myFile.first.c_str());
		}
    }

    //load new partner files
    std::set<std::string> newFiles;
	for (auto theirFile : m_sharedFiles.value())
	{
		if (alreadyLoadedFiles.find(getFileName(theirFile.first)) == alreadyLoadedFiles.end())
		{
			loadFile(theirFile.first.c_str());
		}
	}
}

void coVRFileManager::getSharedDataPath()
{
    char *covisepath = getenv("COVISE_PATH");
#ifdef WIN32
    std::vector<std::string> p = split(covisepath, ';');
#else
    std::vector<std::string> p = split(covisepath, ':');
#endif
    for (auto path : p)
    {
		convertBackslash(path);
		int delimiter = path.rfind('/');
		std::string link = path.erase(delimiter, path.length()- delimiter) + "/sharedData";
        if (fileExist(link))
        {
			m_sharedDataLink = link;
			return;
        }
    }
}

void coVRFileManager::convertBackslash(std::string & path)
{
    for (char &c : path)
      c == '\\' ? c = '/' : c = c;
}

std::string coVRFileManager::remoteFetch(const std::string& filePath, int fileOwner)
{

	if(!cover->isVRBconnected())
        return "";
    const char *buf = nullptr;
    int numBytes = 0;
    if (coVRMSController::instance()->isMaster())
    {
        TokenBuffer rtb;
        rtb << filePath;
        rtb << coVRCommunication::instance()->getID();
        rtb << fileOwner;
        Message m(rtb);
        m.type = COVISE_MESSAGE_VRB_REQUEST_FILE;
        cover->sendVrbMessage(&m);
    }
    //wait for the file
    std::unique_ptr<Message> mymsg;
    do
    {
        std::unique_ptr<Message> msg(new Message);
        if (coVRMSController::instance()->isMaster())
            OpenCOVER::instance()->vrbc()->wait(msg.get());

        coVRMSController::instance()->syncMessage(msg.get());
        //cache all send file messages
        if (msg->type == COVISE_MESSAGE_VRB_SEND_FILE)
        {
            m_sendFileMessages.push_back(std::move(msg));
        }
        else
        {
            coVRCommunication::instance()->handleVRB(*msg);
            if(!coVRPartnerList::instance()->get(fileOwner))
            {
                std::cerr << "RemoteFetch aborted: file owner disconneted" << std::endl;
                return "";
            }
        }
        
        int myID;
        std::string fn;
        auto m = m_sendFileMessages.begin();
        //find out if my file has been received
        while (m != m_sendFileMessages.end())
        {
            TokenBuffer tb(m->get());
            tb.rewind();
            tb >> myID;
            tb >> fn;
            if (fn == std::string(filePath) && myID == coVRCommunication::instance()->getID())
            {
                mymsg = std::move(*m);
                m_sendFileMessages.erase(m);
                m = m_sendFileMessages.end();
            }
            else
            {
                ++m;
            }
        }
    } while (!mymsg);

    
    TokenBuffer tb(mymsg.get());
    int myID;
    std::string fn;
    tb >> myID; // this should be my ID
    tb >> fn; //this should be the requested file
    tb >> numBytes;
    if (numBytes <= 0)
    {
        return "";
    }
    buf = tb.getBinary(numBytes);
    return writeRemoteFetchedFile(filePath, buf, numBytes);

}

std::string coVRFileManager::httpFetch(const std::string &url)
{
#if defined(HAVE_LIBCURL)
  std::string readBuffer;

  httpclient::curl::GET get(url);
  if (httpclient::curl::Request().httpRequest(get, readBuffer))
  {
    return writeRemoteFetchedFile(url, readBuffer.data(), readBuffer.size());
  }
  else
  {
    std::cerr << "coVRFileManager::httpFetch: getting " << url << " failed" << std::endl;
  }
#else
  std::cerr << "coVRFileManager::httpFetch: cannot get " << url << " - no CURL" << std::endl;
#endif
  return "";
}

int coVRFileManager::getFileId(const std::string &url)
{
	std::string p = url;
	makeRelativeToSharedDataLink(p);
	for (size_t i = 0; i < m_sharedFiles.value().size(); i++)
	{
		if (m_sharedFiles.value()[i].first == p)
		{
			return i;
		}
	}
	return -1;
}
void coVRFileManager::sendFile(TokenBuffer &tb)
{
    const char *filename;
    tb >> filename;
    int requestorsID;
    tb >> requestorsID;
    std::string validPath(filename);
    //if filenot found
    if (!fileExist(validPath))
    {
        //search file under sharedDataPath
        makeRelativeToSharedDataLink(validPath);
        validPath = m_sharedDataLink + validPath;
    }
	TokenBuffer rtb;
	rtb << requestorsID;
	rtb << filename;

	serializeFile(validPath, rtb);
	coVRCommunication::instance()->send(rtb, COVISE_MESSAGE_VRB_SEND_FILE);

}
std::string coVRFileManager::getFileName(const std::string &fileName)
{
    fs::path p(fileName);
    return p.filename().string();
    std::string name;
    for (size_t i = fileName.length() - 1; i > 0; --i)
    {
        if (fileName[i] == '/' || fileName[i] == '\\')
        {
            return name;
        }
        name.insert(name.begin(), fileName[i]);
    }
    return fileName;
}
std::string coVRFileManager::cutFileName(const std::string &fileName)
{
    std::string name = fileName;
    for (size_t i = fileName.length() - 1; i > 0; --i)
    {
        name.pop_back();
        if (fileName[i] == '/' || fileName[i] == '\\')
        {
            return name;
        }

    }
    return "";
}
std::string coVRFileManager::reduceToAlphanumeric(const std::string &str)
{
    std::locale C("C");
    std::string red;
    for (auto c: str)
    {
        // reduce to ASCII before feeding to isalnum in order to cope with invalid streams
        if (!(c & 0x80) && std::isalnum(c, C))
            red.push_back(c);
    }
    return red;
}

std::string coVRFileManager::writeRemoteFetchedFile(const std::string& filePath, const char* content, int size)
{
    createRemoteFetchDir();
    fs::path path{filePath};
    auto fileName = path.filename().string();
    auto ms = coVRMSController::instance();
    std::string p = remoteFetchPath;
    if (remoteFetchPathShared && ms->isSlave()) //if shared, write a shared file on master and tmp files on slaves to counter slowly updating network filesystems
        p = remoteFetchPathTmp ;
    p += "/" + getRemoteFetchHashPrefix(filePath, remoteFetchHashPrefix);
    try
    {
        if (!fs::exists(p))
            fs::create_directories(p);
    }
    catch (fs::filesystem_error)
    {
        fs::create_directories(p);
    }
    p += path.filename().string();

    if ((size > 0) && !fileExist(p))
    {
#ifndef _WIN32
        int fd = open(p.c_str(), O_RDWR | O_CREAT, 0777);
#else
        int fd = open(p.c_str(), O_RDWR | O_CREAT | O_BINARY, 0777);
#endif
        if (fd != -1)
        {
            if (int wroteBytes = write(fd, content, size) != size)
            {
                //warn("remoteFetch: temp file write error\n");
                cerr << fileName << " writing file error: " << "wrote bytes = " << wroteBytes << " received bytes = " << size << endl;
                p = "";
            }
            close(fd);
        }
        else
        {
            cerr << "opening file " << p << " failed";
            p = "";
        }
    }
    return p;
}
int coVRFileManager::guessFileOwner(const std::string& fileName)
{

	int fileOwner = -1;
	int bestmatch = 0;
	for (auto p : m_sharedFiles.value())
	{
		int match = 0;
		for (size_t i = 0; i < std::min(p.first.length(), fileName.length()); i++)
		{
			if (p.first[i] == fileName[i])
			{
				++match;
			}
		}
		if (match > bestmatch)
		{
			bestmatch = match;
			fileOwner = p.second;
		}
	}
	return fileOwner;
}
bool coVRFileManager::serializeFile(const std::string& fileName, covise::TokenBuffer& tb)
{
	struct stat statbuf;


	if (stat(fileName.c_str(), &statbuf) < 0)
	{
		tb << 0;
		return false;
	}
#ifdef _WIN32
	int fdesc = open(fileName.c_str(), O_RDONLY | O_BINARY);
#else
	int fdesc = open(fileName.c_str(), O_RDONLY);
#endif
	if (fdesc > 0)
	{
		tb << (int)statbuf.st_size;
		char* buf = (char*)tb.allocBinary(statbuf.st_size);
		int n = read(fdesc, buf, statbuf.st_size);
		if (n == -1)
		{
			cerr << "coVRCommunication::handleVRB: read failed: " << strerror(errno) << endl;
		}
		close(fdesc);
	}
	else
	{
		cerr << " file access error, could not open " << fileName << endl;
		tb << 0;
		return false;
	}
	return true;
}
std::string coVRFileManager::cutStringAt(const std::string &s, char delimiter)
{
	std::string r;
	auto it = s.begin();
	while (it != s.end() && *it != delimiter)
	{
		r.push_back(*it);
		++it;
	}
	return r;
}

std::string coVRFileManager::resolveEnvs(const std::string& s)
{
	std::string stringWithoutEnvs;
#ifdef WIN32	
	char delimiter = '%';

#else 
	char delimiter = '$';
	char delimiter2 = '/';
#endif
	auto it = s.begin();
	auto lastIt = s.begin();
	while (it != s.end())
	{
		if (*it == delimiter)
		{
			stringWithoutEnvs.append(lastIt, it);
			++it;
			std::string env;
#ifdef WIN32
			while (*it != delimiter)
#else		
			while(*it != delimiter2)
#endif
			{

				env.push_back(*it);
				++it;
			}

			auto e = getenv(env.c_str());
            if(!e){
                std::cerr << "can not resolve environment variable " << env << "!" << std::endl;
                return "";
            }

            env = e;
            env = cutStringAt(env, ';');
#ifndef WIN32
			env.push_back(delimiter2);
#endif // !WIN32
			stringWithoutEnvs += env;
			++it;
			lastIt = it;
		}
		++it;
	}
	stringWithoutEnvs.append(lastIt, s.end());
	return stringWithoutEnvs;
}

const std::string &coVRFileManager::getMainFile() const
{
    return m_mainFile;
}
}
