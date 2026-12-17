cmake_minimum_required(VERSION 3.14)
project(SofaJS)

include(cmake/functions.cmake)

sofa_find_package(Sofa.Simulation.Graph REQUIRED)
sofa_find_package(Sofa.Component REQUIRED)
sofa_find_package(SofaPhysicsAPI REQUIRED)

set(SOFAJS_SRC "src")

set(HEADER_FILES
    ${SOFAJS_SRC}/SofaJS_Bindings.h
    ${SOFAJS_SRC}/SofaJS_Scene.h
    ${SOFAJS_SRC}/scenes/TemplateScene.h
    ${SOFAJS_SRC}/scenes/SimpleXMLScene.h
    ${SOFAJS_SRC}/scenes/TetrahedronFEMXMLScene.h
    ${SOFAJS_SRC}/scenes/ExternalXMLScene.h
)

set(SOURCE_FILES
    ${SOFAJS_SRC}/SofaJS_Bindings.cpp
    ${SOFAJS_SRC}/SofaJS_Scene.cpp
    # ${SOFAJS_SRC}/scenes/SimpleXMLScene.cpp
    ${SOFAJS_SRC}/scenes/TetrahedronFEMXMLScene.cpp
    ${SOFAJS_SRC}/scenes/ExternalXMLScene.cpp
)

set(SOFAJS_DEPENDENCIES
    SofaPhysicsAPI
)

set(HTML_SHELL_FILE
    ${CMAKE_CURRENT_SOURCE_DIR}/html/babylonjs_shell.html
)

set(SOFAJS_JS_API SofaJS_SOFA.js)

set(SOFAJS_LIB_TARGET ${PROJECT_NAME})
set(SOFAJS_DUMMY_TARGET ${PROJECT_NAME}_dummy)
set(SOFAJS_EXE_TARGET ${PROJECT_NAME})
set(SOFAJS_ASSET_DIR ${CMAKE_CURRENT_SOURCE_DIR}/data)

# Either build a static library (.a) for Unity
# or generate a js/html to be executable by nodejs
option(SOFAJS_BUILD_JS_FILE "Build js+html files (executable by nodejs)" OFF)

### Executable
if(SOFAJS_BUILD_JS_FILE) 

    list(APPEND SOURCE_FILES
        ${SOFAJS_SRC}/Main.cpp
    )
    add_executable(${SOFAJS_EXE_TARGET} ${SOURCE_FILES} ${HEADER_FILES})

    if(DEFINED EMSCRIPTEN)
        # assets need to be at the root of the **build** dir
        # FILE(COPY )
        set(SOFA_EMSCRIPTEN_FLAGS "\
            -s ALLOW_MEMORY_GROWTH=1 -s WASM=1 \
            -sEXPORTED_RUNTIME_METHODS=ccall,cwrap,HEAPF32,HEAP32,FS \
            -sEXPORTED_FUNCTIONS=_free,_malloc \
            --shell-file ${HTML_SHELL_FILE} \
            -s MINIFY_HTML=0 \
            --preload-file ${SOFAJS_ASSET_DIR}@/data \
            ")
        set_target_properties(${SOFAJS_EXE_TARGET} PROPERTIES
          LINK_FLAGS ${SOFA_EMSCRIPTEN_FLAGS}
        )

        target_link_options(${SOFAJS_EXE_TARGET} PUBLIC "-Wl,--whole-archive")
        set(CMAKE_EXECUTABLE_SUFFIX ".html")
    endif()

    target_include_directories(${SOFAJS_EXE_TARGET} PUBLIC ${SOFAJS_SRC})
    target_link_libraries(${SOFAJS_EXE_TARGET} PUBLIC ${SOFAJS_DEPENDENCIES} tinyxml2::tinyxml2)
    
    # copy the JS file exposing the public API alongside the produced html file
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/html/${SOFAJS_JS_API} ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/SofaJS_SOFA.js COPYONLY)

### Static library
else()
    add_library(${SOFAJS_DUMMY_TARGET} STATIC ${SOURCE_FILES} ${HEADER_FILES})

    if(DEFINED EMSCRIPTEN)
        set_target_properties(${SOFAJS_DUMMY_TARGET} PROPERTIES
          LINK_FLAGS "-s ALLOW_MEMORY_GROWTH=1 -s USE_PTHREADS=1 -s WASM=1 "
        )
        target_link_options(${SOFAJS_DUMMY_TARGET} PUBLIC "-Wl,--whole-archive")
    endif()

    target_include_directories(${SOFAJS_DUMMY_TARGET} PUBLIC ${SOFAJS_SRC})
    target_link_libraries(${SOFAJS_DUMMY_TARGET} PUBLIC ${SOFAJS_DEPENDENCIES})

    bundle_static_library(${SOFAJS_DUMMY_TARGET} ${SOFAJS_LIB_TARGET})
endif()
