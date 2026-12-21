/* This file is part of COVISE.
   License: LGPL 2+ */

#pragma once

#include <array>
#include <string>

namespace vive
{
struct RopeModel
{
    static constexpr int strands = 7; // Six outer strands and the core
    static constexpr int wires = 7;   // Six outer wires and the core
    using Color = std::array<float, 4>;

    float length = 1000;
    float strandTwist = 200; // Wire pitch within a strand
    float ropeTwist = 600;   // Strand pitch around the rope
    std::array<float, strands> strandLength;
    std::array<std::array<float, wires>, strands> wireLength;
    std::array<std::array<Color, wires>, strands> color;

    RopeModel();
    void reset();
    bool save(const std::string &filename) const;
    bool load(const std::string &filename);
};
}
