cmake_minimum_required(VERSION 3.22)


############# extlibs ##############

# STB (header-only)
set(STB_ROOT "${CMAKE_CURRENT_LIST_DIR}/stb" CACHE PATH "STB directory")
# DiffLib
set(difflib_ROOT "${CMAKE_CURRENT_LIST_DIR}/difflib" CACHE PATH "DiffLib directory")
# json
set(nlohmann_json_DIR "${CMAKE_CURRENT_LIST_DIR}/nlohmann_json/share/cmake/nlohmann_json" CACHE PATH "nlohmann_json directory")
####################################
