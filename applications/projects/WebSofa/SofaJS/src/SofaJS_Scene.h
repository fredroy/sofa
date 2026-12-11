#include <string>

#include <sofa/simulation/Node.h>

class SofaPhysicsSimulation;

namespace sofajs
{
    void preSetup(SofaPhysicsSimulation* simu);
    int postSetup(sofa::simulation::NodeSPtr root, SofaPhysicsSimulation* simu);
    sofa::simulation::NodeSPtr setupTetrahedronFEMXMLScene();
    sofa::simulation::NodeSPtr setupExternalXMLScene();
}
