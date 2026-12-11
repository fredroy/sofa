/******************************************************************************
*                 SOFA, Simulation Open-Framework Architecture                *
*                    (c) 2006 INRIA, USTL, UJF, CNRS, MGH                     *
*                                                                             *
* This program is free software; you can redistribute it and/or modify it     *
* under the terms of the GNU General Public License as published by the Free  *
* Software Foundation; either version 2 of the License, or (at your option)   *
* any later version.                                                          *
*                                                                             *
* This program is distributed in the hope that it will be useful, but WITHOUT *
* ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or       *
* FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for    *
* more details.                                                               *
*                                                                             *
* You should have received a copy of the GNU General Public License along     *
* with this program. If not, see <http://www.gnu.org/licenses/>.              *
*******************************************************************************
* Authors: The SOFA Team and external contributors (see Authors.txt)          *
*                                                                             *
* Contact information: contact@sofa-framework.org                             *
******************************************************************************/
#include "SofaPhysicsAPI.h"
#include "SofaPhysicsSimulation.h"

#include <sofa/helper/io/Image.h>

#include <sofa/helper/system/FileSystem.h>
#include <sofa/helper/Utils.h>
#include <sofa/helper/system/FileRepository.h>
#include <sofa/helper/system/SetDirectory.h>
#include <sofa/helper/system/PluginManager.h>
#include <sofa/helper/BackTrace.h>
#include <sofa/core/ObjectFactory.h>
#include <sofa/core/objectmodel/GUIEvent.h>

#include <sofa/simulation/Simulation.h>

#include <sofa/gui/common/GUIManager.h>
#include <sofa/gui/common/init.h>

#include <sofa/helper/init.h>

#include <sofa/type/Vec.h>

#include <cmath>
#include <iostream>

#include <sofa/simulation/graph/init.h>
#include <sofa/simpleapi/SimpleApi.h>

#include <sofa/simulation/common/xml/BaseElement.h>
#include <sofa/simulation/common/xml/ObjectElement.h>
#include <sofa/simulation/DefaultTaskScheduler.h>
#include <sofa/simulation/MainTaskSchedulerFactory.h>

#include <sofa/helper/logging/ConsoleMessageHandler.h>

SofaPhysicsAPI::SofaPhysicsAPI(bool useGUI, int GUIFramerate)
    : impl(new SofaPhysicsSimulation(useGUI, GUIFramerate))
{
    sofa::simulation::graph::init();
}

SofaPhysicsAPI::~SofaPhysicsAPI()
{
    if (impl != nullptr)
    {
        delete impl;
        impl = nullptr;
    }
}

const char *SofaPhysicsAPI::APIName()
{
    return impl->APIName();
}

int SofaPhysicsAPI::load(const char* filename)
{
    return impl->load(filename);
}

int SofaPhysicsAPI::unload()
{
    return impl->unload();
}

void SofaPhysicsAPI::addDataRepository(const char* path)
{
    sofa::helper::system::DataRepository.addFirstPath(path);
}

const char* SofaPhysicsAPI::loadSofaIni(const char* pathIniFile)
{
    auto sofaIniFilePath = std::string(pathIniFile);

    std::map<std::string, std::string> iniFileValues = sofa::helper::Utils::readBasicIniFile(sofaIniFilePath);
    std::string shareDir = "SHARE_DIR Path Not found";
    // and add them to DataRepository
    if (iniFileValues.find("SHARE_DIR") != iniFileValues.end())
    {
        shareDir = iniFileValues["SHARE_DIR"];
        if (!sofa::helper::system::FileSystem::isAbsolute(shareDir))
            shareDir = "./" + shareDir;
        sofa::helper::system::DataRepository.addFirstPath(shareDir);
    }
    if (iniFileValues.find("EXAMPLES_DIR") != iniFileValues.end())
    {
        std::string examplesDir = iniFileValues["EXAMPLES_DIR"];
        if (!sofa::helper::system::FileSystem::isAbsolute(examplesDir))
            examplesDir = "./" + examplesDir;
        sofa::helper::system::DataRepository.addFirstPath(examplesDir);
    }
    if (iniFileValues.find("PYTHON_DIR") != iniFileValues.end())
    {
        std::string pythonDir = iniFileValues["PYTHON_DIR"];
        if (!sofa::helper::system::FileSystem::isAbsolute(pythonDir))
            pythonDir = "./" + pythonDir;
        sofa::helper::system::DataRepository.addFirstPath(pythonDir);
    }

    const size_t len = shareDir.length() + 1;
    char* cstr = new char[len];
    strncpy(cstr, shareDir.c_str(), len);
    cstr[len - 1] = '\0';

    return cstr;
}

int SofaPhysicsAPI::loadPlugin(const char* pluginPath)
{
    return impl->loadPlugin(pluginPath);
}

void SofaPhysicsAPI::createScene()
{
    return impl->createScene();
}

void SofaPhysicsAPI::start()
{
    impl->start();
}

void SofaPhysicsAPI::stop()
{
    impl->stop();
}

void SofaPhysicsAPI::step()
{
    impl->step();
}

void SofaPhysicsAPI::reset()
{
    impl->reset();
}

void SofaPhysicsAPI::resetView()
{
    impl->resetView();
}

void SofaPhysicsAPI::sendValue(const char* name, double value)
{
    impl->sendValue(name, value);
}

unsigned int SofaPhysicsAPI::getNbOutputMeshes() const
{
    return impl->getNbOutputMeshes();
}

SofaPhysicsOutputMesh* SofaPhysicsAPI::getOutputMeshPtr(unsigned int meshID) const
{
    return impl->getOutputMeshPtr(meshID);
}

SofaPhysicsOutputMesh* SofaPhysicsAPI::getOutputMeshPtr(const char* name) const
{
    return impl->getOutputMeshPtr(name);
}

SofaPhysicsOutputMesh** SofaPhysicsAPI::getOutputMesh(unsigned int meshID)
{
    return impl->getOutputMesh(meshID);
}

SofaPhysicsOutputMesh** SofaPhysicsAPI::getOutputMeshes()
{
    return impl->getOutputMeshes();
}

bool SofaPhysicsAPI::isAnimated() const
{
    return impl->isAnimated();
}

void SofaPhysicsAPI::setAnimated(bool val)
{
    impl->setAnimated(val);
}

double SofaPhysicsAPI::getTimeStep() const
{
    return impl->getTimeStep();
}

void SofaPhysicsAPI::setTimeStep(double dt)
{
    impl->setTimeStep(dt);
}

double SofaPhysicsAPI::getTime() const
{
    return impl->getTime();
}

double SofaPhysicsAPI::getCurrentFPS() const
{
    return impl->getCurrentFPS();
}

double* SofaPhysicsAPI::getGravity() const
{
    return impl->getGravity();
}

int SofaPhysicsAPI::getGravity(double* values) const
{
    return impl->getGravity(values);
}

void SofaPhysicsAPI::setGravity(double* gravity)
{
    impl->setGravity(gravity);
}

int SofaPhysicsAPI::activateMessageHandler(bool value)
{
    return impl->activateMessageHandler(value);
}

int SofaPhysicsAPI::getNbMessages()
{
    return impl->getNbMessages();
}

const char* SofaPhysicsAPI::getMessage(int messageId, int& msgType)
{
    std::string value = impl->getMessage(messageId, msgType);
    const size_t len = value.length() + 1;
    char* cstr = new char[len];
    strncpy(cstr, value.c_str(), len);
    cstr[len - 1] = '\0';
    return cstr;
}

int SofaPhysicsAPI::clearMessages()
{
    return impl->clearMessages();
}



const char* SofaPhysicsAPI::getSceneFileName() const
{
    return impl->getSceneFileName();
}

unsigned int SofaPhysicsAPI::getNbDataMonitors()
{
    return impl->getNbDataMonitors();
}

SofaPhysicsDataMonitor** SofaPhysicsAPI::getDataMonitors()
{
    return impl->getDataMonitors();
}

unsigned int SofaPhysicsAPI::getNbDataControllers()
{
    return impl->getNbDataControllers();
}

SofaPhysicsDataController** SofaPhysicsAPI::getDataControllers()
{
    return impl->getDataControllers();
}

////////////////////////////////////////
////////////////////////////////////////
////////////////////////////////////////

using namespace sofa::defaulttype;
using namespace sofa::core::objectmodel;

static sofa::core::ObjectFactory::ClassEntry::SPtr classVisualModel;
using sofa::helper::logging::MessageDispatcher;
using sofa::helper::logging::LoggingMessageHandler;
using sofa::helper::logging::ConsoleMessageHandler;

SofaPhysicsSimulation::SofaPhysicsSimulation(bool useGUI_, int GUIFramerate_)
    : m_msgIsActivated(false)
{
    sofa::helper::init();
    static bool first = true;
    if (first)
    {
#if (EMSCRIPTEN)

        // global variables which are not init if used with static libraries
        sofa::helper::Creator<sofa::simulation::xml::BaseElement::NodeFactory, sofa::simulation::xml::ObjectElement> ObjectNodeClass("Object");
        [[maybe_unused]] const bool DefaultTaskSchedulerRegistered = sofa::simulation::MainTaskSchedulerFactory::registerScheduler(
            sofa::simulation::DefaultTaskScheduler::name(),
            &sofa::simulation::DefaultTaskScheduler::create);
#endif
        first = false;
    }    


    // create message handler
    m_loggingMsgHandler = new LoggingMessageHandler(); // useful for unity
    MessageDispatcher::clearHandlers();
    MessageDispatcher::addHandler(m_loggingMsgHandler);
    MessageDispatcher::addHandler(new ConsoleMessageHandler()); // useful for JS

    m_RootNode = NULL;

    assert(sofa::simulation::MainSimulation::getSimulation());

    sofa::core::ObjectFactory::AddAlias("VisualModel", "OglModel", true,
            &classVisualModel);

    sofa::helper::system::PluginManager::getInstance().init();

    timeTicks = sofa::helper::system::thread::CTime::getRefTicksPerSec();
    frameCounter = 0;
    currentFPS = 0.0;
    lastRedrawTime = 0;
}

SofaPhysicsSimulation::~SofaPhysicsSimulation()
{
    for (std::map<SofaOutputMesh*, SofaPhysicsOutputMesh*>::const_iterator it = outputMeshMap.begin(), itend = outputMeshMap.end(); it != itend; ++it)
    {
        if (it->second) delete it->second;
    }
    outputMeshMap.clear();

    if ( useGUI ) {
      // GUI Cleanup
      //groot = dynamic_cast<sofa::simulation::Node*>( sofa::gui::common::GUIManager::CurrentSimulation() );

      //if (groot!=NULL)
      //  sofa::simulation::MainSimulation::getSimulation()->unload(groot);


      //sofa::gui::common::GUIManager::closeGUI();
    }

    MessageDispatcher::rmHandler(m_msgHandler);

    if (m_msgIsActivated)
        m_loggingMsgHandler->deactivate();

    const auto& msgHandlers = MessageDispatcher::getHandlers();
    for(auto* msgHandler : msgHandlers)
    {
        if (msgHandler != nullptr)
        {
            MessageDispatcher::rmHandler(msgHandler);
            delete msgHandler;
        }
    }

    m_loggingMsgHandler = nullptr;
}

const char *SofaPhysicsSimulation::APIName()
{
    return "SofaPhysicsSimulation API";
}

int SofaPhysicsSimulation::load(const char* cfilename)
{
    std::string filename = cfilename;
    sofa::helper::BackTrace::autodump();

    sofa::helper::system::DataRepository.findFile(filename);
    m_RootNode = sofa::simulation::node::load(filename.c_str());

    int result = API_SUCCESS;
    if (m_RootNode.get())
    {
        sceneFileName = filename;
        sofa::simulation::node::initRoot(m_RootNode.get());
        result = updateOutputMeshes();
    }
    else
    {
        m_RootNode = sofa::simulation::MainSimulation::getSimulation()->createNewGraph("");
        return API_SCENE_FAILED;
    }

    lastRedrawTime = sofa::helper::system::thread::CTime::getRefTime();

    return result;
}

int SofaPhysicsSimulation::unload()
{
    if (m_RootNode.get())
    {
        sofa::simulation::node::unload(m_RootNode);
    }
    else
    {
        msg_error("SofaPhysicsSimulation") << "Error: can't get scene root node.";
        return API_SCENE_NULL;
    }

    return API_SUCCESS;
}

int SofaPhysicsSimulation::loadPlugin(const char* pluginPath)
{
    sofa::helper::system::PluginManager::PluginLoadStatus plugres = sofa::helper::system::PluginManager::getInstance().loadPlugin(pluginPath);
    if (plugres == sofa::helper::system::PluginManager::PluginLoadStatus::SUCCESS || plugres == sofa::helper::system::PluginManager::PluginLoadStatus::ALREADY_LOADED)
        return API_SUCCESS;
    else if (plugres == sofa::helper::system::PluginManager::PluginLoadStatus::INVALID_LOADING)
        return API_PLUGIN_INVALID_LOADING;
    else if (plugres == sofa::helper::system::PluginManager::PluginLoadStatus::MISSING_SYMBOL)
        return API_PLUGIN_MISSING_SYMBOL;
    else if (plugres == sofa::helper::system::PluginManager::PluginLoadStatus::PLUGIN_FILE_NOT_FOUND)
        return API_PLUGIN_FILE_NOT_FOUND;
    else
        return API_PLUGIN_LOADING_FAILED;
}

void SofaPhysicsSimulation::createScene()
{
    m_RootNode = sofa::simulation::MainSimulation::getSimulation()->createNewGraph("root");
    sofa::simpleapi::createObject(m_RootNode, "CollisionPipeline", { {"name","Collision Pipeline"} });
    sofa::simpleapi::createObject(m_RootNode, "BruteForceBroadPhase", { {"name","Broad Phase Detection"} });
    sofa::simpleapi::createObject(m_RootNode, "BVHNarrowPhase", { {"name","Narrow Phase Detection"} });
    sofa::simpleapi::createObject(m_RootNode, "MinProximityIntersection", { {"name","Proximity"},
                                                               {"alarmDistance", "0.3"},
                                                               {"contactDistance", "0.2"} });

    sofa::simpleapi::createObject(m_RootNode, "CollisionResponse", {
                                {"name", "Contact Manager"},
                                {"response", "PenalityContactForceField"}
        });

    if (m_RootNode.get())
    {
        m_RootNode->setGravity({ 0,-9.8,0 });
        this->createScene_impl();

        sofa::simulation::node::initRoot(m_RootNode.get());

        updateOutputMeshes();
    }
    else
        std::cerr <<"Error: can't get m_RootNode" << std::endl;
}

void SofaPhysicsSimulation::createScene_impl()
{
    if (!m_RootNode.get())
        return;
}


void SofaPhysicsSimulation::sendValue(const char* name, double value)
{
    // send a GUIEvent to the tree
    if (m_RootNode!=0)
    {
        std::ostringstream oss;
        oss << value;
        sofa::core::objectmodel::GUIEvent event("",name,oss.str().c_str());
        m_RootNode->propagateEvent(sofa::core::ExecParams::defaultInstance(), &event);
    }
    this->update();
}

bool SofaPhysicsSimulation::isAnimated() const
{
    if (getScene())
        return getScene()->getContext()->getAnimate();
    return false;
}

void SofaPhysicsSimulation::setAnimated(bool val)
{
    if (val) start();
    else stop();
}

double SofaPhysicsSimulation::getTimeStep() const
{
    if (getScene())
        return getScene()->getContext()->getDt();
    else
        return 0.0;
}

void SofaPhysicsSimulation::setTimeStep(double dt)
{
    if (getScene())
    {
        getScene()->getContext()->setDt(dt);
    }
}

double SofaPhysicsSimulation::getTime() const
{
    if (getScene())
        return getScene()->getContext()->getTime();
    else
        return 0.0;
}

double SofaPhysicsSimulation::getCurrentFPS() const
{
    return currentFPS;
}

double *SofaPhysicsSimulation::getGravity() const
{
    double* gravityVec = new double[3];

    if (getScene())
    {
        const auto& g = getScene()->getContext()->getGravity();
        gravityVec[0] = g.x();
        gravityVec[1] = g.y();
        gravityVec[2] = g.z();
    }

    return gravityVec;
}

int SofaPhysicsSimulation::getGravity(double* values) const
{
    if (getScene())
    {
        const auto& g = getScene()->getContext()->getGravity();
        values[0] = g.x();
        values[1] = g.y();
        values[2] = g.z();
        return API_SUCCESS;
    }
    else
    {
        return API_SCENE_NULL;
    }
}

void SofaPhysicsSimulation::setGravity(double* gravity)
{
    const auto& g = sofa::type::Vec3d(gravity[0], gravity[1], gravity[2]);
    getScene()->getContext()->setGravity(g);
}


void SofaPhysicsSimulation::start()
{
    if (isAnimated()) return;
    if (getScene())
    {
        getScene()->getContext()->setAnimate(true);
        //animatedChanged();
    }
}

void SofaPhysicsSimulation::stop()
{
    if (!isAnimated()) return;
    if (getScene())
    {
        getScene()->getContext()->setAnimate(false);
        //animatedChanged();
    }
}


void SofaPhysicsSimulation::reset()
{
    if (getScene())
    {
        sofa::simulation::node::reset(getScene());
        this->update();
    }
}

void SofaPhysicsSimulation::resetView()
{
    if (getScene() && currentCamera)
    {
        currentCamera->setDefaultView(getScene()->getGravity());
        if (!sceneFileName.empty())
        {
            std::string viewFileName = sceneFileName + ".view";
            if (!currentCamera->importParametersFromFile(viewFileName))
                currentCamera->setDefaultView(getScene()->getGravity());
        }
    }
}

void SofaPhysicsSimulation::update()
{
}

void SofaPhysicsSimulation::step()
{
    sofa::simulation::Node* groot = getScene();
    if (!groot) return;
    beginStep();
    sofa::simulation::node::animate(groot);
    sofa::simulation::node::updateVisual(groot);
    endStep();
}

void SofaPhysicsSimulation::beginStep()
{
}

void SofaPhysicsSimulation::endStep()
{
    update();
    updateCurrentFPS();
    updateOutputMeshes();
}

void SofaPhysicsSimulation::updateCurrentFPS()
{
    if (frameCounter==0)
    {
        sofa::helper::system::thread::ctime_t t = sofa::helper::system::thread::CTime::getRefTime();
        for (int i=0; i<10; i++)
            stepTime[i] = t;
    }
    else
    {
        if ((frameCounter%10) == 0)
        {
            sofa::helper::system::thread::ctime_t curtime = sofa::helper::system::thread::CTime::getRefTime();
            int i = ((frameCounter/10)%10);
            currentFPS = ((double)timeTicks / (curtime - stepTime[i]))*(frameCounter<100?frameCounter:100);
            stepTime[i] = curtime;
        }
    }
    ++frameCounter;
}

int SofaPhysicsSimulation::updateOutputMeshes()
{
    sofa::simulation::Node* groot = getScene();
    if (!groot)
    {
        sofaOutputMeshes.clear();
        outputMeshes.clear();

        return API_SCENE_NULL;
    }
    sofaOutputMeshes.clear();    
    groot->get<SofaOutputMesh>(&sofaOutputMeshes, sofa::core::objectmodel::BaseContext::SearchRoot);

    outputMeshes.resize(sofaOutputMeshes.size());

    for (unsigned int i=0; i<sofaOutputMeshes.size(); ++i)
    {
        SofaOutputMesh* sMesh = sofaOutputMeshes[i];
        SofaPhysicsOutputMesh*& oMesh = outputMeshMap[sMesh];
        if (oMesh == NULL)
        {
            oMesh = new SofaPhysicsOutputMesh;
            oMesh->impl->setObject(sMesh);
        }
        outputMeshes[i] = oMesh;
    }

    return sofaOutputMeshes.size();
}

unsigned int SofaPhysicsSimulation::getNbOutputMeshes() const
{
    return outputMeshes.size();
}

SofaPhysicsOutputMesh* SofaPhysicsSimulation::getOutputMeshPtr(unsigned int meshID) const
{
    if (meshID >= outputMeshes.size())
        return nullptr;
    else
        return outputMeshes[meshID];
}

SofaPhysicsOutputMesh* SofaPhysicsSimulation::getOutputMeshPtr(const char* name) const
{
    const auto nameStr = std::string(name);
    for (SofaPhysicsOutputMesh* mesh : outputMeshes)
    {
        if (nameStr.compare(std::string(mesh->getName())) == 0)
            return mesh;
    }

    return nullptr;
}

SofaPhysicsOutputMesh** SofaPhysicsSimulation::getOutputMesh(unsigned int meshID)
{
    if (meshID >= outputMeshes.size())
        return nullptr;
    else
        return &(outputMeshes[meshID]);
}

SofaPhysicsOutputMesh** SofaPhysicsSimulation::getOutputMeshes()
{
    if (outputMeshes.empty())
        return nullptr;
    else
        return &(outputMeshes[0]);
}


int SofaPhysicsSimulation::activateMessageHandler(bool value)
{
    if (value)
        m_loggingMsgHandler->activate();
    else
        m_loggingMsgHandler->deactivate();

    m_msgIsActivated = value;

    return API_SUCCESS;
}

int SofaPhysicsSimulation::getNbMessages()
{
    return static_cast<int>(m_loggingMsgHandler->getMessages().size());
}

std::string SofaPhysicsSimulation::getMessage(int messageId, int& msgType)
{
    const std::vector<sofa::helper::logging::Message>& msgs = m_loggingMsgHandler->getMessages();

    if (messageId >= (int)msgs.size()) {
        msgType = -1;
        return "Error messageId out of bounds";
    }

    msgType = static_cast<int>(msgs[messageId].type());
    return msgs[messageId].messageAsString();
}

int SofaPhysicsSimulation::clearMessages()
{
    m_loggingMsgHandler->reset();

    return API_SUCCESS;
}


unsigned int SofaPhysicsSimulation::getNbDataMonitors()
{

#if SOFAPHYSICSAPI_HAVE_SOFAVALIDATION == 1
    return dataMonitors.size();
#else
    msg_error("SofaPhysicsSimulation") << "did not implement getNbDataMonitors()";
    return 0;
#endif
}

SofaPhysicsDataMonitor** SofaPhysicsSimulation::getDataMonitors()
{
#if SOFAPHYSICSAPI_HAVE_SOFAVALIDATION == 1
    if (dataMonitors.empty())
    {
        sofa::simulation::Node* groot = getScene();
        if (!groot)
        {
            return nullptr;
        }
        groot->get<SofaDataMonitor>(&sofaDataMonitors, sofa::core::objectmodel::BaseContext::SearchDown);
        dataMonitors.resize(sofaDataMonitors.size());
        for (unsigned int i=0; i<sofaDataMonitors.size(); ++i)
        {
            SofaDataMonitor* sData = sofaDataMonitors[i];
            SofaPhysicsDataMonitor* oData = new SofaPhysicsDataMonitor;
            oData->impl->setObject(sData);
            dataMonitors[i] = oData;
        }
    }
    return &(dataMonitors[0]);
#else
    msg_error("SofaPhysicsSimulation") << "did not implement getDataMonitors()";
    return nullptr;
#endif
}

unsigned int SofaPhysicsSimulation::getNbDataControllers()
{
#if SOFAPHYSICSAPI_HAVE_SOFAVALIDATION == 1
    return dataControllers.size();
#else
    msg_error("SofaPhysicsSimulation") << "did not implement getNbDataControllers()";
    return 0;
#endif
}

SofaPhysicsDataController** SofaPhysicsSimulation::getDataControllers()
{
#if SOFAPHYSICSAPI_HAVE_SOFAVALIDATION == 1
    if (dataControllers.empty())
    {
        sofa::simulation::Node* groot = getScene();
        if (!groot)
        {
            return nullptr;
        }
        groot->get<SofaDataController>(&sofaDataControllers, sofa::core::objectmodel::BaseContext::SearchDown);
        dataControllers.resize(sofaDataControllers.size());
        for (unsigned int i=0; i<sofaDataControllers.size(); ++i)
        {
            SofaDataController* sData = sofaDataControllers[i];
            SofaPhysicsDataController* oData = new SofaPhysicsDataController;
            oData->impl->setObject(sData);
            dataControllers[i] = oData;
        }
    }
    return &(dataControllers[0]);
#else
    msg_error("SofaPhysicsSimulation") << "did not implement getDataControllers()";
    return nullptr;
#endif
}
