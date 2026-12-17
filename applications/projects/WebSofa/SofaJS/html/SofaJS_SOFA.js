var SOFA_API = {
    // "global" variables related to SOFA
    sofaIsLoaded : false,
    mapSofaMeshBabylonMesh : new Object(),

    testAPI : function () {
        const result = Module.ccall(
                  "SofaJS_testCall", // name of C function
                  'number', // return type
                  null, // argument types
                  null // arguments
        );
        return result;
    },

    loadNoResource : function () {
        if(!SOFA_API.sofaIsLoaded)
        {
            const result = Module.ccall("SofaJS_loadInternal", 'number', null, null);
            SOFA_API.sofaIsLoaded = true;
            return result;
        }
        else
        {
            console.log("A scene was already loaded");
        }
        return 0;
    },

    load : function () {
        if(!SOFA_API.sofaIsLoaded)
        {
            const result = Module.ccall("SofaJS_loadExternal", 'number', null, null);
            SOFA_API.sofaIsLoaded = true;
            return result;
        }
        else
        {
            console.log("A scene was already loaded");
        }
        return 0;
    },


    step : function () {
        const result = Module.ccall("SofaJS_step", 'number', null, null);
        return result;
    },

    setupMeshes : function () {
        const nbMeshes = Module.ccall("SofaJS_getNbMeshes", 'number', null, null);
        console.log("nb Meshes " + nbMeshes);

        for (let i = 0; i < nbMeshes; i++) {
            const meshID = Module.ccall("SofaJS_getMeshID", 'string', ['number'], [i]);
            console.log("Mesh ID for mesh"+ i + " is " + meshID);

            const nbVertices = Module.ccall("SofaJS_getNbVertices", 'number', ['string'], [meshID]);
            console.log("Number of vertices for Mesh "+ i + " ID "+ meshID + " is " + nbVertices);

            const nbTriangles = Module.ccall("SofaJS_getNbTriangles", 'number', ['string'], [meshID]);
            console.log("Number of triangles for Mesh "+ i + " ID "+ meshID + " is " + nbTriangles);

            const vertexSizeByte = nbVertices*3*4;
            var vertexBuffer = Module._malloc(vertexSizeByte); // float is 4 bytes
            const verticesRes = Module.ccall("SofaJS_getVertices", 'number', ['string', 'number'], [meshID, vertexBuffer]);

            const triangleSizeByte = nbTriangles*3*4;
            var triangleBuffer = Module._malloc(triangleSizeByte); // int is 4 bytes
            const trianglesRes = Module.ccall("SofaJS_getTriangles", 'number', ['string', 'number'], [meshID, triangleBuffer]);

            //Create a custom mesh  
            var customMesh = new BABYLON.Mesh(meshID, scene);
            
            //Set arrays for positions and indices    
            //Create a vertexData object
            var vertexData = new BABYLON.VertexData();

            const v = vertexBuffer / 4;    // byte address -> element index
            const t = triangleBuffer / 4;

            // slice() copies the data out of wasm memory
            vertexData.positions = Module.HEAPF32.slice(v, v + nbVertices * 3);
            vertexData.indices   = Module.HEAP32.slice(t, t + nbTriangles * 3);

            Module._free(vertexBuffer);
            Module._free(triangleBuffer);

            //Empty array to contain calculated values or normals added
            var normals = [];
            //Calculations of normals added
            BABYLON.VertexData.ComputeNormals(vertexData.positions, vertexData.indices, normals);
            vertexData.normals = normals;

            // console.log(vertexData.positions);
            //console.log(vertexData.indices);

            //Apply vertexData to custom mesh
            vertexData.applyToMesh(customMesh, true); // 2nd parameter allows updates
            customMesh.flipFaces(true);
            
            /******Display custom mesh in wireframe view to show its creation****************/
            var mat = new BABYLON.StandardMaterial("mat", scene);
            mat.wireframe = false;
            customMesh.material = mat;
            /*******************************************************************************/

            // register the mapping SOFA <-> Babylon mesh mapping
            SOFA_API.mapSofaMeshBabylonMesh[meshID] = customMesh;
        } 
        
    },

    updateMeshes : function () {
        // This is only applicable when objects will never be deleted/added during the simulation
        // todo: a complete refresh function (repopulating the mappings, etc)
        for (const meshID in SOFA_API.mapSofaMeshBabylonMesh) {
            const babylonMesh = SOFA_API.mapSofaMeshBabylonMesh[meshID];

            const nbVertices = Module.ccall("SofaJS_getNbVertices", 'number', ['string'], [meshID]);
            const nbFloats = nbVertices * 3;

            const vertexBuffer = Module._malloc(nbFloats * 4); // malloc takes bytes
            Module.ccall("SofaJS_getVertices", 'number', ['string', 'number'], [meshID, vertexBuffer]);

            const start = vertexBuffer / 4; // HEAPF32 is indexed in floats
            const newPositions = Module.HEAPF32.slice(start, start + nbFloats);
            Module._free(vertexBuffer);

            babylonMesh.updateVerticesData(BABYLON.VertexBuffer.PositionKind, newPositions);

            const normals = [];
            BABYLON.VertexData.ComputeNormals(newPositions, babylonMesh.getIndices(), normals);
            babylonMesh.updateVerticesData(BABYLON.VertexBuffer.NormalKind, normals);
        }
    }
}