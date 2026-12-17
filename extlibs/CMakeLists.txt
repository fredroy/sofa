cmake_minimum_required(VERSION 3.22)


############# extlibs ##############

# STB (header-only)
set(STB_ROOT "${CMAKE_CURRENT_LIST_DIR}/stb" CACHE PATH "STB directory")
# DiffLib
set(difflib_ROOT "${CMAKE_CURRENT_LIST_DIR}/difflib" CACHE PATH "DiffLib directory")

# tinyxml2
if(EMSCRIPTEN)
    include(FetchContent)

    set(BUILD_SHARED_LIBS ON)
    set(tinyxml2_BUILD_TESTING OFF)

    FetchContent_Declare(tinyxml2
        GIT_REPOSITORY https://github.com/leethomason/tinyxml2.git
        GIT_TAG 11.0.0
    )
    FetchContent_MakeAvailable(tinyxml2)

    # tinyxml2 doesn't link Sofa.Config, so it needs the flag itself
    target_link_options(tinyxml2 PRIVATE "-sFAKE_DYLIBS")

    unset(BUILD_SHARED_LIBS)
endif()


# json
set(nlohmann_json_DIR "${CMAKE_CURRENT_LIST_DIR}/nlohmann_json/share/cmake/nlohmann_json" CACHE PATH "nlohmann_json directory")
####################################
