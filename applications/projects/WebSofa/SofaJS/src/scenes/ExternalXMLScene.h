#include <string>

#include <sofa/simulation/Node.h>

#include <scenes/TemplateScene.h>

struct ExternalXMLScene : public TemplateScene
{
    sofa::simulation::NodeSPtr getRoot() final;

    const double dt{ 0.01 };
    const std::size_t nbSteps{ 1000 };
};

