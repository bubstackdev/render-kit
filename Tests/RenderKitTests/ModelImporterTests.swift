import Foundation
import Metal
import simd
import Testing
@testable import RenderKit

/// Writes small model files into a temp folder.
private final class Scratch {
    let dir: URL
    init() throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent("models-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }
    deinit { try? FileManager.default.removeItem(at: dir) }

    func write(_ name: String, _ data: Data) throws -> URL {
        let url = dir.appendingPathComponent(name)
        try data.write(to: url)
        return url
    }
}

/// A two-material glTF: a hull quad and an accent triangle, offset and scaled so normalization
/// has something to undo. Built from raw floats so the test documents the binary layout.
private func sampleGLTF() -> (json: [String: Any], bin: Data) {
    var bin = Data()
    func put(_ values: [Float]) { values.forEach { var v = $0; bin.append(Data(bytes: &v, count: 4)) } }
    func putIndices(_ values: [UInt16]) { values.forEach { var v = $0; bin.append(Data(bytes: &v, count: 2)) } }
    // Positions: quad (4) + triangle (3), centred at (10, 0, 0), size 4.
    put([8, 0, -2, 12, 0, -2, 12, 0, 2, 8, 0, 2, 10, 1, 0, 12, 1, 0, 10, 2, 0]) // 84 bytes
    putIndices([0, 2, 1, 0, 3, 2, 0, 1, 2, 0]) // 20 bytes (last pads to 4)
    let json: [String: Any] = [
        "asset": ["version": "2.0"],
        "scene": 0,
        "scenes": [["nodes": [0]]],
        "nodes": [["mesh": 0, "scale": [2, 2, 2]]],
        "meshes": [["primitives": [
            ["attributes": ["POSITION": 0], "indices": 1, "material": 0],
            ["attributes": ["POSITION": 2], "indices": 3, "material": 1],
        ]]],
        "accessors": [
            ["bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"],
            ["bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"],
            ["bufferView": 0, "byteOffset": 48, "componentType": 5126, "count": 3, "type": "VEC3"],
            ["bufferView": 1, "byteOffset": 12, "componentType": 5123, "count": 3, "type": "SCALAR"],
        ],
        "bufferViews": [
            ["buffer": 0, "byteOffset": 0, "byteLength": 84],
            ["buffer": 0, "byteOffset": 84, "byteLength": 20],
        ],
        "buffers": [["byteLength": bin.count]],
        "materials": [
            ["name": "Hull", "pbrMetallicRoughness": ["baseColorFactor": [0.5, 0.25, 0.125, 1], "metallicFactor": 0.8, "roughnessFactor": 0.3]],
            ["name": "Hull_Accent", "emissiveFactor": [0, 0.5, 0]],
        ],
    ]
    return (json, bin)
}

@Suite struct ModelImport {
    @Test func gltfWithEmbeddedBufferImportsAndNormalizes() throws {
        let s = try Scratch()
        var (json, bin) = sampleGLTF()
        json["buffers"] = [["byteLength": bin.count, "uri": "data:application/octet-stream;base64," + bin.base64EncodedString()]]
        let url = try s.write("ship.gltf", try JSONSerialization.data(withJSONObject: json))
        let model = try ModelImporter.load(url)

        #expect(model.vertices.count == 9)
        // Normalized: centred and fitting a unit sphere.
        let radius = model.vertices.map { simd_length(SIMD3($0.position.x, $0.position.y, $0.position.z)) }.max()!
        #expect(abs(radius - 1) < 1e-4)
        // Material factors and naming conventions are carried per vertex.
        let hull = model.vertices[0], accent = model.vertices[8]
        #expect(hull.color.x == 0.5 && hull.color.w == 0.3 && hull.extra.z == 0.8)
        #expect(hull.position.w == 0 && accent.position.w == 1)
        #expect(accent.normal.w == 0.5)
        // Same (absent) texture → one part.
        #expect(model.parts.count == 1 && model.parts[0].count == 9)
    }

    @Test func glbContainerIsRead() throws {
        let s = try Scratch()
        var (json, bin) = sampleGLTF()
        json["buffers"] = [["byteLength": bin.count]]
        var jsonData = try JSONSerialization.data(withJSONObject: json)
        while jsonData.count % 4 != 0 { jsonData.append(0x20) }
        var glb = Data()
        func u32(_ v: Int) { var x = UInt32(v); glb.append(Data(bytes: &x, count: 4)) }
        glb.append(Data("glTF".utf8)); u32(2); u32(12 + 8 + jsonData.count + 8 + bin.count)
        u32(jsonData.count); u32(0x4E4F_534A); glb.append(jsonData)
        u32(bin.count); u32(0x004E_4942); glb.append(bin)
        let model = try ModelImporter.load(try s.write("ship.glb", glb))
        #expect(model.vertices.count == 9)
    }

    @Test func yawTurnsTheModel() throws {
        let s = try Scratch()
        var (json, bin) = sampleGLTF()
        json["buffers"] = [["byteLength": bin.count, "uri": "data:application/octet-stream;base64," + bin.base64EncodedString()]]
        let url = try s.write("ship.gltf", try JSONSerialization.data(withJSONObject: json))
        let plain = try ModelImporter.load(url)
        let turned = try ModelImporter.load(url, yawDegrees: 90)
        // +90° about Y maps +X to -Z.
        let p = plain.vertices[1].position, q = turned.vertices[1].position
        #expect(abs(q.z + p.x) < 1e-4 && abs(q.x - p.z) < 1e-4)
    }

    @Test func gltfEmissivePulseIsOptIn() throws {
        let scratch = try Scratch()
        var (json, bin) = sampleGLTF()
        json["buffers"] = [["byteLength": bin.count, "uri": "data:application/octet-stream;base64,\(bin.base64EncodedString())"]]
        json["materials"] = [
            ["emissiveFactor": [0.13, 0.7, 0.5], "extras": ["armadaEmissivePulse": true]],
            ["emissiveFactor": [0.13, 0.7, 0.5], "extras": "Unrelated exporter metadata"],
        ]
        let url = try scratch.write("emission.gltf", JSONSerialization.data(withJSONObject: json))
        let vertices = try ModelImporter.load(url).vertices
        #expect(vertices.prefix(6).allSatisfy { $0.normal.w == -0.7 })
        #expect(vertices.suffix(3).allSatisfy { $0.normal.w == 0.7 })
    }

    @Test func gltfEmittersKeepTheirAuthoredColourUnlessTeamTinted() throws {
        let scratch = try Scratch()
        var (json, bin) = sampleGLTF()
        json["buffers"] = [["byteLength": bin.count, "uri": "data:application/octet-stream;base64,\(bin.base64EncodedString())"]]
        json["materials"] = [
            // Grey factor and the team flag: glows in the faction accent (offset by 16), colour untouched.
            ["emissiveFactor": [0.4, 0.4, 0.4], "extras": ["armadaTeamEmissive": true],
             "pbrMetallicRoughness": ["baseColorFactor": [1, 0.5, 0.25, 1]]],
            // A coloured factor: its hue at the base colour's brightness, so the shader glows in it.
            ["emissiveFactor": [0.6, 0.3, 0], "pbrMetallicRoughness": ["baseColorFactor": [0.5, 0.5, 0.5, 1]]],
        ]
        let url = try scratch.write("emitters.gltf", JSONSerialization.data(withJSONObject: json))
        let vertices = try ModelImporter.load(url).vertices
        let team = try #require(vertices.first), authored = try #require(vertices.last)
        #expect(abs(team.normal.w - (MeshVertex.teamOffset + 0.4)) < 1e-5)
        #expect(SIMD3(team.color.x, team.color.y, team.color.z) == SIMD3(1, 0.5, 0.25))
        #expect(abs(authored.normal.w - 0.6) < 1e-5)
        #expect(abs(authored.color.x - 0.5) < 1e-5 && abs(authored.color.y - 0.25) < 1e-5 && authored.color.z == 0)
    }

    @Test func emissiveCodeKeepsPulseSignAndTeamOffset() {
        #expect(MeshVertex.emissiveCode(0, pulse: true, team: true) == 0)
        #expect(MeshVertex.emissiveCode(0.5, pulse: false, team: false) == 0.5)
        #expect(MeshVertex.emissiveCode(0.5, pulse: true, team: true) == -16.5)
        #expect(MeshVertex.emissiveCode(50, pulse: false, team: false) < 8)  // never reads as team-tinted
    }

    @Test func gltfPointLightsFollowNodeAndModelTransforms() throws {
        let scratch = try Scratch()
        var (json, bin) = sampleGLTF()
        json["buffers"] = [["byteLength": bin.count, "uri": "data:application/octet-stream;base64,\(bin.base64EncodedString())"]]
        json["scenes"] = [["nodes": [0, 1]]]
        json["nodes"] = [
            ["mesh": 0, "scale": [2, 2, 2]],
            ["translation": [3, 1, 0], "scale": [2, 2, 2], "children": [2]],
            ["translation": [1, 2, 0], "extensions": ["KHR_lights_punctual": ["light": 0]]],
        ]
        json["extensionsUsed"] = ["KHR_lights_punctual"]
        json["extensions"] = ["KHR_lights_punctual": ["lights": [
            ["type": "point", "range": 4, "intensity": 9, "color": [1, 0.5, 0.25]],
        ]]]
        let url = try scratch.write("dock.gltf", JSONSerialization.data(withJSONObject: json))
        let plain = try ModelImporter.load(url)
        let turned = try ModelImporter.load(url, yawDegrees: 90)
        let light = try #require(plain.pointLights.first)
        let rotated = try #require(turned.pointLights.first)
        let scale: Float = 1 / sqrt(36)
        #expect(plain.pointLights.count == 1)
        #expect(simd_length(light.position - SIMD3(-15, 3, 0) * scale) < 1e-4)
        #expect(abs(light.range - 4 * scale) < 1e-4)
        #expect(simd_length(light.colorAndIntensity - SIMD4(1, 0.5, 0.25, 9 * scale * scale)) < 1e-4)
        #expect(simd_length(rotated.position - SIMD3(light.position.z, light.position.y, -light.position.x)) < 1e-4)
    }

    @MainActor @Test func gltfHardpointsFollowParentTransformAndYaw() throws {
        let scratch = try Scratch()
        var (json, bin) = sampleGLTF()
        json["buffers"] = [["byteLength": bin.count, "uri": "data:application/octet-stream;base64,\(bin.base64EncodedString())"]]
        json.removeValue(forKey: "scenes") // The loader should still walk each root once.
        json["nodes"] = [
            ["mesh": 0, "scale": [2, 2, 2]],
            ["translation": [3, 1, 0], "scale": [2, 2, 2], "children": [2, 3, 4, 5, 6]],
            ["name": "armada:engine:port", "translation": [1, 2, 0], "rotation": [0, 1, 0, 0], "scale": [0.2, 0.2, 0.2]],
            ["name": "armada:weapon:test_pulse:bow", "translation": [2, 1, 0]],
            ["name": "armada:dock:alpha", "translation": [1, 0, 0]],
            ["name": "armada:weapon:test_pulse", "translation": [1, 0, 0]],
            ["name": "armada:breakup-anchor:crescent", "translation": [1, 2, 0]],
        ]
        let url = try scratch.write("hardpoints.gltf", JSONSerialization.data(withJSONObject: json))
        let model = try ModelImporter.load(url, yawDegrees: 90)
        #expect(model.hardpoints.map(\.kind) == [.engine, .weapon("test_pulse"), .dock, .breakupAnchor])
        #expect(model.hardpoints.map(\.label) == ["port", "bow", "alpha", "crescent"])
        let engine = try #require(model.hardpoints.first)
        #expect(model.hardpoints.last?.position == engine.position)
        #expect(simd_length(engine.position - SIMD3<Float>(0, 0.5, 2.5)) < 1e-4)
        #expect(simd_length(engine.direction - SIMD3<Float>(0, 0, 1)) < 1e-4)
        #expect(abs(engine.scale - 0.4 / 6) < 1e-4)
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let library = MeshLibrary(device: device)
        let id = try library.loadModel(key: "hardpoints", url: url, yawDegrees: 90)
        let outlets = library.meshes[Int(id)].engineOutlets
        #expect(outlets.count == 1)
        #expect(outlets.first?.position == engine.position)
        #expect(outlets.first?.direction == engine.direction)
        #expect(!library.meshes[Int(library.id(for: "builtin:wedge"))].engineOutlets.isEmpty)
    }

    @MainActor @Test func gltfHardpointsIncludeDriveSensorAndShieldMarkers() throws {
        let scratch = try Scratch()
        var (json, bin) = sampleGLTF()
        json["buffers"] = [["byteLength": bin.count, "uri": "data:application/octet-stream;base64,\(bin.base64EncodedString())"]]
        json.removeValue(forKey: "scenes")
        json["nodes"] = [
            ["mesh": 0],
            ["name": "armada:impulse:port", "translation": [-1, 0, 0], "rotation": [0, 1, 0, 0], "scale": [0.1, 0.1, 0.1]],
            ["name": "armada:rcs:fore-port", "translation": [1, 0, -1]],
            ["name": "armada:sensor:deflector", "translation": [1, 0, 0]],
            ["name": "armada:shield:hull", "scale": [3, 3, 3]],
            ["name": "armada:shield:hull:extra"],
        ]
        let url = try scratch.write("drive.gltf", JSONSerialization.data(withJSONObject: json))
        let model = try ModelImporter.load(url)
        #expect(model.hardpoints.map(\.kind) == [.impulse, .rcs, .sensor, .shield])
        #expect(model.hardpoints.map(\.label) == ["port", "fore-port", "deflector", "hull"])
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let library = MeshLibrary(device: device)
        let id = try library.loadModel(key: "drive", url: url)
        #expect(library.meshes[Int(id)].engineOutlets.count == 1)
    }

    @Test func objLoadsThroughModelIO() throws {
        let s = try Scratch()
        let obj = """
        v -1 -1 0
        v 1 -1 0
        v 1 1 0
        v -1 1 0
        f 1 2 3
        f 1 3 4
        """
        let model = try ModelImporter.load(try s.write("plate.obj", Data(obj.utf8)))
        #expect(model.vertices.count == 6)
        #expect(model.vertices.allSatisfy { abs(simd_length(SIMD3($0.normal.x, $0.normal.y, $0.normal.z)) - 1) < 1e-3 })
    }

    @Test func badInputsAreRejected() throws {
        let s = try Scratch()
        #expect(throws: ModelImportError.self) { try ModelImporter.load(try s.write("ship.fbx", Data("x".utf8))) }
        let escaping: [String: Any] = [
            "asset": ["version": "2.0"], "buffers": [["byteLength": 4, "uri": "../../secret.bin"]],
        ]
        #expect(throws: ModelImportError.self) {
            try ModelImporter.load(try s.write("evil.gltf", try JSONSerialization.data(withJSONObject: escaping)))
        }
    }

    @Test func gltfBatchesRespectNormalMapScale() throws {
        let scratch = try Scratch()
        var (json, bin) = sampleGLTF()
        let uvOffset = bin.count
        let uv: [Float] = [0, 0, 1, 0, 1, 1, 0, 1]
        bin.append(contentsOf: uv.withUnsafeBytes { Data($0) })
        var views = try #require(json["bufferViews"] as? [[String: Int]])
        views.append(["buffer": 0, "byteOffset": uvOffset, "byteLength": bin.count - uvOffset])
        json["bufferViews"] = views
        var accessors = try #require(json["accessors"] as? [[String: Any]])
        accessors.append(["bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"])
        json["accessors"] = accessors
        json["buffers"] = [["byteLength": bin.count, "uri": "data:application/octet-stream;base64,\(bin.base64EncodedString())"]]
        let uri = "data:image/png;base64,AAEC"
        json["images"] = [["uri": uri]]
        json["textures"] = [["source": 0]]
        json["materials"] = [
            ["normalTexture": ["index": 0, "scale": 0.5]],
            ["normalTexture": ["index": 0]],
        ]
        json["meshes"] = [["primitives": [
            ["attributes": ["POSITION": 0, "TEXCOORD_0": 4], "indices": 1, "material": 0],
            ["attributes": ["POSITION": 2, "TEXCOORD_0": 4], "indices": 3, "material": 1],
            ["attributes": ["POSITION": 2], "indices": 3, "material": 1],
        ]]]
        let url = try scratch.write("normal.gltf", JSONSerialization.data(withJSONObject: json))
        let model = try ModelImporter.load(url)
        #expect(model.parts.map(\.count) == [6, 3, 3])
        #expect(model.parts.map { $0.normalMap?.scale } == [0.5, 1, nil])
        let texture = try #require(model.parts.first?.normalMap?.texture)
        if case let .encoded(bytes) = texture {
            #expect(bytes == Data([0, 1, 2]))
        } else {
            Issue.record("Expected an embedded normal texture")
        }
    }

    @MainActor @Test func meshLibraryUploadsImportedModel() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let s = try Scratch()
        var (json, bin) = sampleGLTF()
        json["buffers"] = [["byteLength": bin.count, "uri": "data:application/octet-stream;base64," + bin.base64EncodedString()]]
        let url = try s.write("ship.gltf", try JSONSerialization.data(withJSONObject: json))
        let library = MeshLibrary(device: device)
        let id = try library.loadModel(key: "models/ship.gltf", url: url)
        #expect(try library.loadModel(key: "models/ship.gltf", url: url) == id) // cached
        #expect(library.meshes[Int(id)].vertexCount == 9)
        #expect(MemoryLayout<MeshVertex>.stride == 64)
    }

    @MainActor @Test func packedSurfaceMapsUseLinearTexturesAndPreserveFallbacks() throws {
        let scratch = try Scratch()
        var (json, bin) = sampleGLTF()
        let uvOffset = bin.count
        let uv: [Float] = [0, 0, 1, 0, 1, 1, 0, 1]
        bin.append(contentsOf: uv.withUnsafeBytes { Data($0) })
        var views = try #require(json["bufferViews"] as? [[String: Int]])
        views.append(["buffer": 0, "byteOffset": uvOffset, "byteLength": bin.count - uvOffset])
        json["bufferViews"] = views
        var accessors = try #require(json["accessors"] as? [[String: Any]])
        accessors.append(["bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"])
        json["accessors"] = accessors
        json["buffers"] = [["byteLength": bin.count, "uri": "data:application/octet-stream;base64,\(bin.base64EncodedString())"]]
        // One pixel with distinct (occlusion, roughness, metalness) values.
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mNwb70IAAK0AZ6NsdLDAAAAAElFTkSuQmCC"
        json["images"] = [["uri": "data:image/png;base64," + png]]
        json["textures"] = [["source": 0]]
        json["materials"] = [
            ["pbrMetallicRoughness": ["metallicFactor": 0.8, "roughnessFactor": 0.3, "metallicRoughnessTexture": ["index": 0]],
             "occlusionTexture": ["index": 0, "strength": 0.4]],
            ["pbrMetallicRoughness": ["metallicFactor": 0.8, "roughnessFactor": 0.3, "metallicRoughnessTexture": ["index": 0]],
             "occlusionTexture": ["index": 0]],
        ]
        json["meshes"] = [["primitives": [
            ["attributes": ["POSITION": 0, "TEXCOORD_0": 4], "indices": 1, "material": 0],
            ["attributes": ["POSITION": 0, "TEXCOORD_0": 4], "indices": 1, "material": 1],
            ["attributes": ["POSITION": 0], "indices": 1, "material": 0],
        ]]]
        let url = try scratch.write("finish.gltf", JSONSerialization.data(withJSONObject: json))
        let model = try ModelImporter.load(url)
        #expect(model.parts.map(\.count) == [6, 6, 6])
        #expect(model.parts.map { $0.occlusionMap?.strength } == [0.4, 1, nil])
        #expect(model.parts.map { $0.metallicRoughnessMap != nil } == [true, true, false])
        #expect(model.vertices.allSatisfy { $0.extra.z == 0.8 && $0.color.w == 0.3 && $0.extra.w == 1 })

        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let library = MeshLibrary(device: device)
        let id = try library.loadModel(key: "finish.gltf", url: url)
        let parts = library.meshes[Int(id)].parts
        let texture = try #require(parts[0].metallicRoughnessTexture)
        #expect(texture.pixelFormat == .rgba8Unorm || texture.pixelFormat == .bgra8Unorm)
        #expect(parts[0].occlusionTexture === texture && parts[1].metallicRoughnessTexture === texture)
        #expect(parts[2].occlusionTexture == nil && parts[2].metallicRoughnessTexture == nil)
    }
}
