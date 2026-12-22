#pragma once

#if defined(_WIN32)
# if defined(Vrml97VIVE_EXPORTS)
#  define VRML97VIVE_EXPORT __declspec(dllexport)
# else
#  define VRML97VIVE_EXPORT __declspec(dllimport)
# endif
#else
# define VRML97VIVE_EXPORT
#endif
