#pragma once

#include <sofa/simulation/fwd.h>

struct TemplateScene
{
    virtual sofa::simulation::NodeSPtr getRoot() = 0;

    const double dt{ 0.01 };
    const std::size_t nbSteps{ 1000 };
};
