cmake_minimum_required(VERSION 3.14)
project(SimpleRunSofa)

sofa_find_package(Sofa.Simulation.Graph REQUIRED)
sofa_find_package(Sofa.Component REQUIRED)

set(SIMPLERUNSOFA_SRC "src")

set(HEADER_FILES
    ${SIMPLERUNSOFA_SRC}/scenes/TemplateScene.h
    ${SIMPLERUNSOFA_SRC}/scenes/SimpleXMLScene.h
    ${SIMPLERUNSOFA_SRC}/scenes/TetrahedronFEMXMLScene.h
)

set(SOURCE_FILES
    ${SIMPLERUNSOFA_SRC}/Main.cpp
    # ${SIMPLERUNSOFA_SRC}/scenes/SimpleXMLScene.cpp
    ${SIMPLERUNSOFA_SRC}/scenes/TetrahedronFEMXMLScene.cpp
)

add_executable(${PROJECT_NAME} ${SOURCE_FILES} ${HEADER_FILES})

if(DEFINED EMSCRIPTEN)
    set_target_properties(
      ${PROJECT_NAME}
      PROPERTIES
      LINK_FLAGS
      "-s ALLOW_MEMORY_GROWTH=1 -s WASM=1 -o SimpleRunSofa.html"
    )
endif()
# s WASM=1 

#target_link_libraries(${PROJECT_NAME} PUBLIC Sofa.Simulation.Graph Sofa.Component)
target_link_libraries(${PROJECT_NAME} PUBLIC 
    Sofa.Simulation.Graph Sofa.Component.ODESolver.Backward Sofa.Component.LinearSolver.Direct 
    Sofa.Component.StateContainer Sofa.Component.SolidMechanics.FEM.Elastic Sofa.Component.Engine.Select Sofa.Component.Constraint.Projective
    Sofa.Component.Topology.Mapping Sofa.Component.Mass 
    Sofa.Component.Topology.Container.Grid ## already By Sofa.Component.Topology.Container.Dynamic
    Sofa.Component.Topology.Container.Dynamic ## By already Sofa.Component.Topology.Mapping
)

if(DEFINED EMSCRIPTEN)
    target_link_options(${PROJECT_NAME} PUBLIC "-Wl,--whole-archive")
    set(CMAKE_EXECUTABLE_SUFFIX ".html")
endif()

target_include_directories(${PROJECT_NAME} PUBLIC ${SIMPLERUNSOFA_SRC})


