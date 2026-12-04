/* This file is part of COVISE.

   You can use it under the terms of the GNU Lesser General Public License
   version 2.1 or later, see lgpl-2.1.txt.
 */

#include "TuioPlugin.h"
#include "TUIO/TuioClient.h"
#include "TUIO/TuioCursor.h"
#include "TUIO/TuioObject.h"
#include <cover/coVRPluginList.h>

#include <cstdlib>

using namespace opencover;

TuioPlugin::TuioPlugin()
    : coVRPlugin(COVER_PLUGIN_NAME)
    , client(new TUIO::TuioClient(3333))
    , multitouchPlugin(nullptr)
{
    coVRTouchTable::instance()->ttInterface = this;
    multitouchPlugin = dynamic_cast<MultitouchPlugin *>(coVRPluginList::instance()->addPlugin("Multitouch"));
    client->addTuioListener(this);
    client->connect();
}

TuioPlugin::~TuioPlugin()
{
    if (client)
    {
        client->disconnect();
        client->removeTuioListener(this);
        delete client;
        client = nullptr;
    }
    if (coVRTouchTable::instance()->ttInterface == this)
        coVRTouchTable::instance()->ttInterface = nullptr;
    if (multitouchPlugin)
        coVRPluginList::instance()->unload(multitouchPlugin);
}

void TuioPlugin::enqueueCursor(CursorEvent::Type type, TUIO::TuioCursor *cursor)
{
    if (!cursor)
        return;
    std::lock_guard<std::mutex> lock(eventMutex);
    cursorEvents.push({type, cursor->getSessionID(), cursor->getX(), cursor->getY()});
}

void TuioPlugin::addTuioCursor(TUIO::TuioCursor *cursor)
{
    enqueueCursor(CursorEvent::Added, cursor);
}

void TuioPlugin::updateTuioCursor(TUIO::TuioCursor *cursor)
{
    enqueueCursor(CursorEvent::Updated, cursor);
}

void TuioPlugin::removeTuioCursor(TUIO::TuioCursor *cursor)
{
    enqueueCursor(CursorEvent::Removed, cursor);
}

void TuioPlugin::preFrame()
{
    std::queue<CursorEvent> events;
    {
        std::lock_guard<std::mutex> lock(eventMutex);
        events.swap(cursorEvents);
    }

    if (!multitouchPlugin)
        return;

    const float width = cover->frontWindowHorizontalSize;
    const float height = cover->frontWindowVerticalSize;
    while (!events.empty())
    {
        const CursorEvent event = events.front();
        events.pop();
        TouchContact contact(event.x * width, (1.0f - event.y) * height,
                             static_cast<int>(event.sessionId));
        switch (event.type)
        {
        case CursorEvent::Added:
            multitouchPlugin->addContact(contact);
            break;
        case CursorEvent::Updated:
            multitouchPlugin->updateContact(contact);
            break;
        case CursorEvent::Removed:
            multitouchPlugin->removeContact(contact);
            break;
        }
    }
}

void TuioPlugin::addTuioObject(TUIO::TuioObject *object)
{
    if (!object)
        return;
    std::lock_guard<std::mutex> lock(eventMutex);
    markers[object->getSessionID()] = {object->getSymbolID(), object->getX(), object->getY(), object->getAngle()};
}

void TuioPlugin::updateTuioObject(TUIO::TuioObject *object)
{
    addTuioObject(object);
}

void TuioPlugin::removeTuioObject(TUIO::TuioObject *object)
{
    if (!object)
        return;
    std::lock_guard<std::mutex> lock(eventMutex);
    markers.erase(object->getSessionID());
}

int TuioPlugin::getMarker(std::string name)
{
    return std::atoi(name.c_str());
}

bool TuioPlugin::isVisible(int id)
{
    std::lock_guard<std::mutex> lock(eventMutex);
    for (const auto &entry : markers)
        if (entry.second.symbolId == id)
            return true;
    return false;
}

osg::Vec2 TuioPlugin::getPosition(int id)
{
    std::lock_guard<std::mutex> lock(eventMutex);
    for (const auto &entry : markers)
        if (entry.second.symbolId == id)
            return osg::Vec2(entry.second.x, 1.0f - entry.second.y);
    return osg::Vec2(0.0f, 0.0f);
}

float TuioPlugin::getOrientation(int id)
{
    std::lock_guard<std::mutex> lock(eventMutex);
    for (const auto &entry : markers)
        if (entry.second.symbolId == id)
            return entry.second.angle;
    return 0.0f;
}

COVERPLUGIN(TuioPlugin)
