#include <iostream>

#include <sofa/simulation/Simulation.h>
#include <sofa/simulation/Node.h>
#include <sofa/simulation/common/SceneLoaderXML.h>
#include <sofa/simpleapi/SimpleApi.h>
#include <sofa/simulation/graph/DAGSimulation.h>

#include <sofa/simulation/graph/init.h>

#include <scenes/SimpleXMLScene.h>
#include <scenes/TetrahedronFEMXMLScene.h>

#include <chrono>

int executeScene()
{
//	sofa::simulation::graph::init();

//    sofa::simulation::Simulation* simu = new sofa::simulation::graph::DAGSimulation();

//    TetrahedronFEMXMLScene scene;

//    auto root = scene.getRoot();
//    if(root)
//    {
//	    root->init(sofa::core::execparams::defaultInstance());

//        const auto startTime = std::chrono::steady_clock::now();
//        for (auto i = 0; i < scene.nbSteps; ++i)
//	    {
//            msg_info("SofaJS") << "Running step " << i << " on " << scene.nbSteps;
//            simu->animate(root.get(), scene.dt);
//	    }

//        const auto endTime = std::chrono::steady_clock::now();

//        const auto duration = (std::chrono::duration_cast<std::chrono::nanoseconds>(endTime - startTime)).count();

//        msg_info("SofaJS") << "Total time: " << duration / 1000 / 1000 << " ms";

//	    simu->unload(root);

//	    return 0;
//    }
//    else
//    {
//        msg_error("SofaJS") << "Error while loading static sceen";
//    	return 1;
//    }

}

int main(int argc, char** argv)
{
    return 123;
    //return executeScene();
}
