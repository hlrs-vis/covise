/* This file is part of COVISE.
   License: LGPL 2+ */

#include "RopeModel.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace vive
{
RopeModel::RopeModel()
{
    reset();
}

void RopeModel::reset()
{
    length = 1000;
    strandTwist = 200;
    ropeTwist = 600;
    strandLength.fill(1);
    for (int s = 0; s < strands; ++s) {
        wireLength[s].fill(1);
        color[s].fill(Color{{.9f, .9f, .9f, 1}});
    }
}

bool RopeModel::save(const std::string &filename) const
{
    std::ofstream out(filename);
    if (!out) return false;
    out << std::setprecision(9)
        << "SimpleRopePlugin Configuration File\n\n[Global Parameters]\n"
        << "Length of Twist of Strand = " << strandTwist << "\n"
        << "Length of Twist of Rope = " << ropeTwist << "\n"
        << "Length Rope = " << length << "\n\n[Length factor of Strands]\n";
    for (int s = 0; s < strands; ++s)
        out << (s == 6 ? "Core Strand" : "Strand") << " = " << s << ", " << strandLength[s] << "\n";
    out << "\n[Wires]\n";
    for (int s = 0; s < strands; ++s)
        for (int w = 0; w < wires; ++w) {
            const auto &c = color[s][w];
            out << (w == 6 ? "Core Wire" : "Wire") << " [S#LRRGBT] = "
                << s << ", " << w << ", " << wireLength[s][w] << ", 10, "
                << c[0] << ", " << c[1] << ", " << c[2] << ", " << c[3] << "\n";
        }
    return static_cast<bool>(out);
}

bool RopeModel::load(const std::string &filename)
{
    std::ifstream in(filename);
    if (!in) return false;
    RopeModel result;
    std::string line, section;
    bool recognized = false;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty() && line.front() == '[') {
            section = line;
            continue;
        }
        auto equals = line.find('=');
        if (equals == std::string::npos) continue;
        const auto key = line.substr(0, equals);
        auto values = line.substr(equals + 1);
        std::replace(values.begin(), values.end(), ',', ' ');
        std::istringstream input(values);
        if (section == "[Global Parameters]") {
            float value;
            if (!(input >> value) || !std::isfinite(value)) return false;
            if (key.find("Length of Twist of Strand") == 0) result.strandTwist = value;
            else if (key.find("Length of Twist of Rope") == 0) result.ropeTwist = value;
            else if (key.find("Length Rope") == 0) result.length = value;
            else continue;
            recognized = true;
        } else if (section == "[Length factor of Strands]") {
            int s; float factor;
            if (!(input >> s >> factor) || s < 0 || s >= strands || !std::isfinite(factor)) return false;
            result.strandLength[s] = std::max(0.f, std::min(1.3f, factor));
        } else if (section == "[Wires]") {
            int s, w;
            float factor, radius, r, g, b, a;
            if (!(input >> s >> w >> factor >> radius >> r >> g >> b >> a) ||
                s < 0 || s >= strands || w < 0 || w >= wires ||
                !std::isfinite(factor) || !std::isfinite(r) || !std::isfinite(g) ||
                !std::isfinite(b) || !std::isfinite(a)) return false;
            auto clamp = [](float x) { return std::max(0.f, std::min(1.f, x)); };
            result.wireLength[s][w] = std::max(0.f, std::min(1.3f, factor));
            result.color[s][w] = Color{{clamp(r), clamp(g), clamp(b), clamp(a)}};
        }
    }
    if (!recognized || !in.eof() || result.length < 100 || result.length > 5000 ||
        std::abs(result.strandTwist) < 2 || std::abs(result.ropeTwist) < 2 ||
        std::abs(result.strandTwist) > 1000 || std::abs(result.ropeTwist) > 1000) return false;
    *this = result;
    return true;
}
}
