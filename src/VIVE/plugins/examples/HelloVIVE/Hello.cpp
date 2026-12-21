/* This file is part of COVISE.
   License: LGPL 2+ */

#include "Hello.h"
#include <cstdio>

Hello::Hello()
    : vive::vvPlugin(VIVE_PLUGIN_NAME)
{
    std::fprintf(stderr, "Hello World\n");
}

Hello::~Hello()
{
    std::fprintf(stderr, "Goodbye\n");
}

VIVEPLUGIN(Hello)
