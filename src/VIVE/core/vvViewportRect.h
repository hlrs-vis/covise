/* This file is part of COVISE.
   License: LGPL 2+ */

#pragma once

#include <cmath>
#include <cstdint>

namespace vive
{
struct ViewportRect
{
    int32_t x = 0, y = 0;
    uint32_t width = 0, height = 0;
};

// Convert normalized COVER coordinates to a Vulkan rectangle.
inline bool viewportRect(float left, float bottom, float right, float top,
                         int width, int height, ViewportRect &rect)
{
    if (width <= 0 || height <= 0 || !(left >= 0 && bottom >= 0 &&
        right <= 1 && top <= 1 && right > left && top > bottom))
        return false;

    // Round shared edges consistently for adjacent viewports.
    const auto x0 = static_cast<int32_t>(std::lround(static_cast<double>(left) * width));
    const auto x1 = static_cast<int32_t>(std::lround(static_cast<double>(right) * width));
    const auto y0 = static_cast<int32_t>(std::lround((1.0 - top) * height));
    const auto y1 = static_cast<int32_t>(std::lround((1.0 - bottom) * height));
    if (x1 <= x0 || y1 <= y0) return false;
    rect = {x0, y0, static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0)};
    return true;
}
}
