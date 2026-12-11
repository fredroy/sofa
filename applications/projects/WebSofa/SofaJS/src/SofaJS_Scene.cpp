#include <SofaJS_Scene.h>

#include <sofa/helper/BackTrace.h>
#include <SofaPhysicsAPI/SofaPhysicsAPI.h>
#include <SofaPhysicsAPI/SofaPhysicsSimulation.h>

#include <sofa/simulation/common/SceneLoaderXML.h>
#include <scenes/TetrahedronFEMXMLScene.h>
#include <scenes/ExternalXMLScene.h>

namespace sofajs
{

void preSetup(SofaPhysicsSimulation* )
{
    sofa::helper::BackTrace::autodump(); // not sure if necessary
}

int postSetup(sofa::simulation::NodeSPtr root, SofaPhysicsSimulation* simu)
{
    int result = API_SUCCESS;
    if (root.get())
    {
        simu->setSceneFileName("scene_xml");
        simu->setRootNode(root);
        sofa::simulation::node::initRoot(root.get());
        result = simu->triggerUpdateOutputMeshes();
    }
    else
    {
        root = sofa::simulation::getSimulation()->createNewGraph("");
        simu->setRootNode(root);
        return API_SCENE_FAILED;
    }

    return result;
}

sofa::simulation::NodeSPtr setupTetrahedronFEMXMLScene()
{
    //TetrahedronFEMXMLScene scene;
    //return scene.getRoot();
    return sofa::simulation::NodeSPtr();
}

sofa::simulation::NodeSPtr setupExternalXMLScene()
{
    ExternalXMLScene scene;
    return scene.getRoot();
}


}
