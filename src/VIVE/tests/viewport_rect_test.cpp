/* This file is part of COVISE.
   License: LGPL 2+ */

#include "../core/vvViewportRect.h"
#include <iostream>

int main()
{
    vive::ViewportRect a, b;
    auto check = [](bool condition, const char *message) {
        if (!condition) std::cerr << message << '\n';
        return condition;
    };
    bool ok = true;
    ok &= check(vive::viewportRect(0, 0, .5f, 1, 101, 80, a) &&
                vive::viewportRect(.5f, 0, 1, 1, 101, 80, b) &&
                a.x == 0 && a.y == 0 && a.width == 51 && a.height == 80 &&
                b.x == 51 && b.width == 50, "Horizontal split");
    ok &= check(vive::viewportRect(0, 0, 1, .5f, 100, 80, a) &&
                vive::viewportRect(0, .5f, 1, 1, 100, 80, b) &&
                a.y == 40 && a.height == 40 && b.y == 0 && b.height == 40,
                "Bottom-left to top-left conversion");
    ok &= check(!vive::viewportRect(0, 0, 1, 1, 0, 80, a) &&
                !vive::viewportRect(.5f, 0, .5f, 1, 100, 80, a) &&
                !vive::viewportRect(0, 0, 1.1f, 1, 100, 80, a) &&
                !vive::viewportRect(0, 0, .001f, 1, 100, 80, a), "Invalid rectangles");
    return ok ? 0 : 1;
}
