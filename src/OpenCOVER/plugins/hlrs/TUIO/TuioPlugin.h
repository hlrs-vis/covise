/* This file is part of COVISE.

   You can use it under the terms of the GNU Lesser General Public License
   version 2.1 or later, see lgpl-2.1.txt.
 */

#ifndef _TUIO_PLUGIN_H
#define _TUIO_PLUGIN_H

#include <cover/coVRPlugin.h>
#include <cover/coVRTouchTable.h>
#include "plugins/hlrs/Multitouch/MultitouchPlugin.h"
#include "TUIO/TuioListener.h"

#include <list>
#include <map>
#include <mutex>
#include <queue>

namespace TUIO
{
class TuioClient;
class TuioCursor;
class TuioObject;
class TuioBlob;
}

class TuioPlugin : public opencover::coVRPlugin,
                   public TUIO::TuioListener,
                   public opencover::coVRTouchTableInterface
{
public:
    TuioPlugin();
    ~TuioPlugin() override;

    void preFrame() override;

    bool isPlanar() override { return true; }

    void addTuioObject(TUIO::TuioObject *object) override;
    void updateTuioObject(TUIO::TuioObject *object) override;
    void removeTuioObject(TUIO::TuioObject *object) override;
    void addTuioCursor(TUIO::TuioCursor *cursor) override;
    void updateTuioCursor(TUIO::TuioCursor *cursor) override;
    void removeTuioCursor(TUIO::TuioCursor *cursor) override;
    void addTuioBlob(TUIO::TuioBlob *) override {}
    void updateTuioBlob(TUIO::TuioBlob *) override {}
    void removeTuioBlob(TUIO::TuioBlob *) override {}
    void refresh(TUIO::TuioTime) override {}

    int getMarker(std::string name) override;
    bool isVisible(int id) override;
    osg::Vec2 getPosition(int id) override;
    float getOrientation(int id) override;

private:
    struct CursorEvent
    {
        enum Type { Added, Updated, Removed } type;
        long sessionId;
        float x;
        float y;
    };

    struct Marker
    {
        int symbolId;
        float x;
        float y;
        float angle;
    };

    void enqueueCursor(CursorEvent::Type type, TUIO::TuioCursor *cursor);

    TUIO::TuioClient *client;
    MultitouchPlugin *multitouchPlugin;
    std::mutex eventMutex;
    std::queue<CursorEvent> cursorEvents;
    std::map<long, Marker> markers;
};

#endif
