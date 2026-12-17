#include <scenes/ExternalXMLScene.h>

#include <sofa/simulation/common/SceneLoaderXML.h>

#include <sofa/simulation/Simulation.h>
#include <sofa/helper/system/FileRepository.h>

#include <sofa/component/animationloop/init.h>
#include <sofa/component/collision/geometry/init.h>
#include <sofa/component/collision/detection/algorithm/init.h>
#include <sofa/component/collision/detection/intersection/init.h>
#include <sofa/component/collision/response/contact/init.h>
#include <sofa/component/constraint/lagrangian/correction/init.h>
#include <sofa/component/constraint/lagrangian/solver/init.h>
#include <sofa/component/io/mesh/init.h>
#include <sofa/component/linearsolver/iterative/init.h>
#include <sofa/component/linearsystem/init.h>
#include <sofa/component/mapping/linear/init.h>
#include <sofa/component/mass/init.h>
#include <sofa/component/integrationscheme/backward/init.h>
#include <sofa/component/statecontainer/init.h>
#include <sofa/component/solidmechanics/fem/elastic/init.h>
#include <sofa/component/topology/container/constant/init.h>
#include <sofa/component/topology/container/grid/init.h>
#include <sofa/component/visual/init.h>

sofa::simulation::NodeSPtr ExternalXMLScene::getRoot()
{
    // not argument for now, we force the caduceus.scn in data/

    // static linking of all necessary components
    sofa::component::animationloop::init();
    sofa::component::collision::geometry::init();
    sofa::component::collision::detection::algorithm::init();
    sofa::component::collision::detection::intersection::init();
    sofa::component::collision::response::contact::init();
    sofa::component::constraint::lagrangian::correction::init();
    sofa::component::constraint::lagrangian::solver::init();
    sofa::component::io::mesh::init();
    sofa::component::linearsolver::iterative::init();
    sofa::component::linearsystem::init();
    sofa::component::mapping::linear::init();
    sofa::component::mass::init();
    sofa::component::integrationscheme::backward::init();
    sofa::component::statecontainer::init();
    sofa::component::solidmechanics::fem::elastic::init();
    sofa::component::topology::container::constant::init();
    sofa::component::topology::container::grid::init();
    sofa::component::visual::init();

    msg_warning("ExternalXMLScene") << "before findFile";
    std::string filename = "/data/caduceus.scn";
    sofa::helper::system::DataRepository.findFile(filename);
    msg_warning("ExternalXMLScene") << "after findFile: " << filename;

    return sofa::simulation::node::load(filename.c_str());
}
