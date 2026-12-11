#include <scenes/SimpleXMLScene.h>

#include <sofa/simulation/common/SceneLoaderXML.h>

#include <sofa/component/init.h>

sofa::simulation::NodeSPtr SimpleXMLScene::getRoot()
{
   // force static-load Sofa.Component
   sofa::component::init();

    const std::string sceneString = R"SCENE_DELIM(
<?xml version='1.0'?>
<Node name='root' gravity='0 0 0' time='0' animate='0'   >
    <DefaultAnimationLoop />
    <MechanicalObject position='0 0 0 4 5 6'/>
    <UniformMass name='m_mass'/>
</Node>;
)SCENE_DELIM";

    return sofa::simulation::SceneLoaderXML::loadFromMemory("scene_xml",
        sceneString.c_str());
}
