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

    load : function () {
        if(!SOFA_API.sofaIsLoaded)
        {
            const result = Module.ccall("SofaJS_loadInternal", 'number', null, null);
            SOFA_API.sofaIsLoaded = true;
            return result;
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
            console.log("Mesh ID for mesh 0 is " + meshID);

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

            //Assign positions and indices to vertexData
            vertexData.positions = new Float32Array(Module.HEAPF32.buffer, vertexBuffer, vertexSizeByte);
            vertexData.indices = new Int32Array(Module.HEAP32.buffer, triangleBuffer, triangleSizeByte);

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
        for(var meshID in SOFA_API.mapSofaMeshBabylonMesh) {
            var babylonMesh = SOFA_API.mapSofaMeshBabylonMesh[meshID];

            const nbVertices = Module.ccall("SofaJS_getNbVertices", 'number', ['string'], [meshID]);

            const vertexSizeByte = nbVertices*3*4;
            var vertexBuffer = Module._malloc(vertexSizeByte); // float is 4 bytes
            const verticesRes = Module.ccall("SofaJS_getVertices", 'number', ['string', 'number'], [meshID, vertexBuffer]);

            var newPositions = new Float32Array(Module.HEAPF32.buffer, vertexBuffer, vertexSizeByte);
            babylonMesh.updateVerticesData(BABYLON.VertexBuffer.PositionKind, newPositions);
        }
    }
}