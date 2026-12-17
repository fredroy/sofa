#pragma once

#if defined(_MSC_VER)
#define EXPORT_API extern "C" __declspec(dllexport)
#elif defined(UNITY_METRO)
#define EXPORT_API __declspec(dllexport) __stdcall
#elif defined(UNITY_WIN)
#define EXPORT_API __declspec(dllexport)
#elif defined(__GNUC__)
#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#define EXPORT_API extern "C" EMSCRIPTEN_KEEPALIVE __attribute__((visibility("default")))
#else
#define EXPORT_API extern "C" __attribute__((visibility("default")))
#endif
#else
#define EXPORT
#pragma warning Unknown dynamic link import/export semantics.
#endif

// For Unity
EXPORT_API int SofaJS_loadFromString(void* api_ptr);

// For JS
EXPORT_API int SofaJS_testCall();
void setupAPI();
EXPORT_API int SofaJS_loadInternal();
EXPORT_API int SofaJS_loadExternal();
EXPORT_API int SofaJS_testMessages();
EXPORT_API int SofaJS_step();

EXPORT_API int SofaJS_getNbMeshes();
EXPORT_API const char* SofaJS_getMeshID(int n);
EXPORT_API int SofaJS_getNbVertices(const char* id);
EXPORT_API int SofaJS_getVertices(const char* id, float* buffer);
EXPORT_API int SofaJS_getNbTriangles(const char* id);
EXPORT_API int SofaJS_getTriangles(const char* id, int* buffer);
