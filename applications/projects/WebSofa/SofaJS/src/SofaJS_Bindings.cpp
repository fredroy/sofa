#include <SofaJS_Bindings.h>

#include <SofaPhysicsAPI/SofaPhysicsAPI.h>
#include <SofaJS_Scene.h>

int SofaJS_loadFromString(void* api_ptr)
{
    SofaPhysicsAPI* api = (SofaPhysicsAPI*)api_ptr;
    if (api)
    {
        sofajs::preSetup(api->impl);
        auto root = sofajs::setupTetrahedronFEMXMLScene();
        const auto result = sofajs::postSetup(root, api->impl);

        return result;
    }
    else
        return API_NULL;
}

// ------------------------
int SofaJS_testCall()
{
    return 2024;
}

static SofaPhysicsAPI* s_API = nullptr;

void setupAPI()
{
    if(!s_API)
    {
        s_API = new SofaPhysicsAPI();
        s_API->addDataRepository("/data");
    }
}

int SofaJS_loadInternal()
{
    setupAPI();

    if(s_API)
    {
        return SofaJS_loadFromString(s_API);
    }

    return 0;
}

int SofaJS_loadExternal()
{
    setupAPI();

    if (s_API)
    {
        sofajs::preSetup(s_API->impl);
        auto root = sofajs::setupExternalXMLScene();
        const auto result = sofajs::postSetup(root, s_API->impl);

        return result;
    }
    else
        return API_NULL;

    return 0;
}

int SofaJS_testMessages()
{
    if(s_API)
    {
        msg_error("SofaJS") << "Here is an ERROR message with msg_";
        msg_warning("SofaJS") << "Here is a WARNING message with msg_";
        msg_info("SofaJS") << "Here is an INFO message with msg_";

        std::cerr << "Here is an ERROR message with STD" << std::endl;
        std::cout << "Here is an OUT message with STD" << std::endl;

        return 1;
    }

    return 0;
}

int SofaJS_getNbVertices()
{
    if(s_API)
    {
        return s_API->getNbOutputMeshes();
    }
    return 0;
}

int SofaJS_step()
{
    if(s_API)
    {
        s_API->step();
        return 1;
    }
    return 0;
}


int SofaJS_getNbMeshes()
{
    if(s_API)
    {
        return s_API->getNbOutputMeshes();
    }
    return 0;
}

const char* SofaJS_getMeshID(int n)
{
    if(s_API)
    {
        SofaPhysicsOutputMesh* mesh = s_API->getOutputMeshPtr(n);
        return mesh->getName();
    }
    return "<NULL>";
}

int SofaJS_getNbVertices(const char* id)
{
    if(s_API)
    {
        SofaPhysicsOutputMesh* mesh = s_API->getOutputMeshPtr(id);
        if (mesh == nullptr)
            return 0;
        else
            return mesh->getNbVertices();
    }
    return 0;
}

int SofaJS_getVertices(const char* id, float* buffer)
{
    if(s_API)
    {
        SofaPhysicsOutputMesh* mesh = s_API->getOutputMeshPtr(id);
        if (mesh == nullptr)
            return 0;
        else
            return mesh->getVPositions(buffer);
    }
    return 0;
}

int SofaJS_getNbTriangles(const char* id)
{
    if(s_API)
    {
        SofaPhysicsOutputMesh* mesh = s_API->getOutputMeshPtr(id);
        if (mesh == nullptr)
            return API_MESH_NULL;
        else
            return mesh->getNbTriangles();
    }
    return 0;
}

int SofaJS_getTriangles(const char* id, int* buffer)
{
    if(s_API)
    {
        SofaPhysicsOutputMesh* mesh = s_API->getOutputMeshPtr(id);
        if (mesh == nullptr)
            return 0;
        else
            return mesh->getTriangles(buffer);
    }
    return 0;
}
