cmake_minimum_required(VERSION 3.22)


############# extlibs ##############

# STB (header-only)
set(STB_ROOT "${CMAKE_CURRENT_LIST_DIR}/stb" CACHE PATH "STB directory")
# DiffLib
set(difflib_ROOT "${CMAKE_CURRENT_LIST_DIR}/difflib" CACHE PATH "DiffLib directory")

# tinyxml2
set(TinyXML2_DIR "${CMAKE_CURRENT_LIST_DIR}/tinyxml2/lib/cmake" CACHE PATH "tinyxml2 directory")
set(TinyXML2_LIBRARY "${CMAKE_CURRENT_LIST_DIR}/tinyxml2/lib/libtinyxml2.a" CACHE PATH "tinyxml2 lib") 
set(TinyXML2_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}/tinyxml2/include" CACHE PATH "tinyxml2 include")

# json
set(nlohmann_json_DIR "${CMAKE_CURRENT_LIST_DIR}/nlohmann_json/share/cmake/nlohmann_json" CACHE PATH "nlohmann_json directory")
####################################
