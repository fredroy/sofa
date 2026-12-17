#include <scenes/TetrahedronFEMXMLScene.h>

#include <sofa/simulation/common/SceneLoaderXML.h>

#include <sofa/component/integrationscheme/backward/init.h>
#include <sofa/component/linearsolver/direct/init.h>
#include <sofa/component/topology/container/grid/init.h>
#include <sofa/component/topology/container/dynamic/init.h>
#include <sofa/component/topology/mapping/init.h>
#include <sofa/component/statecontainer/init.h>
#include <sofa/component/solidmechanics/fem/elastic/init.h>
#include <sofa/component/engine/select/init.h>
#include <sofa/component/constraint/projective/init.h>
#include <sofa/component/mass/init.h>
#include <sofa/component/mapping/linear/init.h>
#include <sofa/component/visual/init.h>


sofa::simulation::NodeSPtr TetrahedronFEMXMLScene::getRoot()
{
    // static linking of all necessary components
    sofa::component::integrationscheme::backward::init(); // EulerImplicitSolver
    sofa::component::linearsolver::direct::init(); // SparseLDLSolver
    sofa::component::topology::container::grid::init(); // RegularGridTopology
    sofa::component::topology::container::dynamic::init(); // TetrahedronSet*
    sofa::component::topology::mapping::init(); // Hexa2TetraTopologicalMapping
    sofa::component::statecontainer::init(); // MechanicalObject
    sofa::component::solidmechanics::fem::elastic::init(); // TetrahedronFEMForceField
    sofa::component::engine::select::init(); // BoxROI
    sofa::component::constraint::projective::init(); // FixedConstraint 
    sofa::component::mass::init(); // DiagonalMass
    sofa::component::mapping::linear::init(); // IdentityMapping
    sofa::component::visual::init(); // VisualModelImpl



    const std::string sceneString = R"SCENE_DELIM(
<?xml version='1.0'?>
<Node name='root' gravity='0 -10 0' time='0' animate='0'   >
    <DefaultAnimationLoop />

    <Node name="Beam_TetrahedronFEMForceField">
        <EulerImplicitIntegrationScheme name="cg_odesolver" printLog="false"  rayleighStiffness="0.1" rayleighMass="0.1" />
        <SparseLDLSolver />

        <RegularGridTopology name="grid" min="-5 -5 0" max="5 5 40" n="5 5 20"/>
        <MechanicalObject template="Vec3d" translation="11 0 0"/>

        <TetrahedronSetTopologyContainer name="Tetra_topo"/>
        <TetrahedronSetTopologyModifier name="Modifier" />
        <TetrahedronSetGeometryAlgorithms template="Vec3d" name="GeomAlgo" />
        <Hexa2TetraTopologicalMapping input="@grid" output="@Tetra_topo" />

        <DiagonalMass massDensity="0.2" />
        <TetrahedronFEMForceField name="FEM" youngModulus="1000" poissonRatio="0.4" computeGlobalMatrix="false"
        method="large" computeVonMisesStress="0" showVonMisesStressPerElement="0"/>

        <BoxROI template="Vec3d" name="box_roi" box="-6 -6 -1 50 6 0.1" drawBoxes="1" />
        <FixedConstraint template="Vec3d" indices="@box_roi.indices" />
        <Node name="Triangles">
            <TriangleSetTopologyContainer name="Container" />
            <TriangleSetTopologyModifier name="Modifier" />
            <TriangleSetGeometryAlgorithms template="Vec3" name="GeomAlgo" />
            <Tetra2TriangleTopologicalMapping name="default8" input="@../Tetra_topo" output="@Container" />
            <Node name="Visu">
                <VisualModelImpl name="Visual" />
                <IdentityMapping template="Vec3,Vec3" name="default12" input="@.." output="@Visual" />
            </Node>
        </Node>
    </Node>
</Node>
)SCENE_DELIM";

    return sofa::simulation::SceneLoaderXML::loadFromMemory("scene_xml",
        sceneString.c_str());
}
