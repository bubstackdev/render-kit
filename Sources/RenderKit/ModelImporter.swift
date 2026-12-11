import Foundation
import ModelIO
import simd

/// Where a part's texture comes from (decoded on the GPU side).
public enum TextureSource: Hashable {
    case encoded(Data)      // PNG/JPEG bytes (glTF embedded images)
    case file(URL)
    case modelIO(MDLTexture)
}

/// A model flattened to non-indexed triangles, grouped into parts by texture.
public struct ImportedModel {
    public struct NormalMap {
        public var texture: TextureSource
        public var scale: Float
    }

    public struct OcclusionMap {
        public var texture: TextureSource
        public var strength: Float
    }

    public struct Part {
        public var start: Int
        public var count: Int
        public var texture: TextureSource?
        public var normalMap: NormalMap?
        public var metallicRoughnessMap: TextureSource? = nil
        public var occlusionMap: OcclusionMap? = nil
        var breakupGroup: String? = nil
        /// glTF `emissiveTexture` (sRGB), multiplying the emitter's colour.
        public var emissiveMap: TextureSource? = nil
    }
    public var vertices: [MeshVertex]
    public var parts: [Part]
    public var pointLights: [ModelPointLight] = []
    public var hardpoints: [ModelHardpoint] = []
}

/// A named attachment frame in the same normalized coordinates as its mesh.
public struct ModelHardpoint {
    public enum Kind: Equatable {
        case engine
        /// Sublight drive glow. Treated as an engine outlet alongside `engine`.
        case impulse
        /// Reaction-control thruster.
        case rcs
        case weapon(String)
        case dock
        case hangar
        /// Sensor or deflector emitter.
        case sensor
        /// Shield volume: position is its centre and scale its radius.
        case shield
        case breakupAnchor

        /// Kinds that RenderKit draws an engine plume for.
        public var isEngineOutlet: Bool { self == .engine || self == .impulse }
    }

    public let kind: Kind
    public let label: String
    public let position: SIMD3<Float>
    public let direction: SIMD3<Float>
    public let scale: Float

    init?(name: String, transform: float4x4) {
        let fields = name.split(separator: ":", omittingEmptySubsequences: false)
        guard fields.count >= 3, fields[0] == "armada", !fields[2].isEmpty else { return nil }
        let kind: Kind
        switch fields[1] {
        case "engine" where fields.count == 3: kind = .engine
        case "impulse" where fields.count == 3: kind = .impulse
        case "rcs" where fields.count == 3: kind = .rcs
        case "sensor" where fields.count == 3: kind = .sensor
        case "shield" where fields.count == 3: kind = .shield
        case "dock" where fields.count == 3: kind = .dock
        case "hangar" where fields.count == 3: kind = .hangar
        case "breakup-anchor" where fields.count == 3: kind = .breakupAnchor
        case "weapon" where fields.count == 4 && !fields[3].isEmpty: kind = .weapon(String(fields[2]))
        default: return nil
        }
        self.init(kind: kind, label: String(fields.last!), transform: transform)
    }

    private init?(kind: Kind, label: String, transform: float4x4) {
        let p = transform.columns.3, forward = transform.columns.0, up = transform.columns.1
        let axis = SIMD3(forward.x, forward.y, forward.z)
        let scale = length(SIMD3(up.x, up.y, up.z))
        guard p.x.isFinite, p.y.isFinite, p.z.isFinite, length(axis).isFinite, length(axis) > 1e-6,
              scale.isFinite, scale > 1e-6 else { return nil }
        self.kind = kind
        self.label = label
        position = SIMD3(p.x, p.y, p.z)
        direction = simd_normalize(axis)
        self.scale = scale
    }

    func normalized(center: SIMD3<Float>, yaw: simd_quatf, scale: Float) -> ModelHardpoint {
        ModelHardpoint(kind: kind, label: label, position: yaw.act((position - center) * scale),
                       direction: yaw.act(direction), scale: self.scale * scale)
    }

    private init(kind: Kind, label: String, position: SIMD3<Float>, direction: SIMD3<Float>, scale: Float) {
        self.kind = kind
        self.label = label
        self.position = position
        self.direction = direction
        self.scale = scale
    }
}

public enum ModelImportError: Error, CustomStringConvertible {
    case unsupportedFormat(String)
    case invalid(String)

    public var description: String {
        switch self {
        case let .unsupportedFormat(ext): return "unsupported model format '.\(ext)'"
        case let .invalid(why): return "invalid model: \(why)"
        }
    }
}

/// Loads ship and station models from pack assets.
///
/// Conventions (documented for pack authors in docs/DESIGN.md):
/// - Y up. Forward is +X; use the def's `modelYaw` (degrees) to turn models authored facing
///   another way (glTF's usual +Z forward needs `modelYaw: 90`).
/// - Models are re-centred and scaled to fit a unit sphere; the def's `radius` sets game size.
/// - Materials: PBR base colour (factor × texture), metallic and roughness are used. A material
///   whose name contains "accent" is painted in the owner's faction colour; emissive materials
///   (or names containing "glow") glow in the faction accent colour.
public enum ModelImporter {
    public static let supportedExtensions: Set<String> = ["gltf", "glb", "usd", "usda", "usdc", "usdz", "obj"]

    public static func load(_ url: URL, yawDegrees: Float = 0) throws -> ImportedModel {
        let ext = url.pathExtension.lowercased()
        var model: ImportedModel
        switch ext {
        case "gltf", "glb": model = try GLTFLoader.load(url)
        case "usd", "usda", "usdc", "usdz", "obj": model = try loadModelIO(url)
        default: throw ModelImportError.unsupportedFormat(ext)
        }
        guard !model.vertices.isEmpty else { throw ModelImportError.invalid("no triangles") }
        normalize(&model, yaw: yawDegrees * .pi / 180)
        return model
    }

    /// Centre on the bounding box, apply yaw, scale to a unit bounding sphere.
    static func normalize(_ model: inout ImportedModel, yaw: Float) {
        var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
        for v in model.vertices {
            let p = SIMD3(v.position.x, v.position.y, v.position.z)
            lo = simd_min(lo, p)
            hi = simd_max(hi, p)
        }
        let center = (lo + hi) / 2
        let rotation = simd_quatf(angle: yaw, axis: SIMD3(0, 1, 0))
        var radius: Float = 0
        for v in model.vertices {
            radius = max(radius, simd_length(SIMD3(v.position.x, v.position.y, v.position.z) - center))
        }
        let scale = radius > 0 ? 1 / radius : 1
        let transform = float4x4(rotation) * .scale(scale) * .translation(-center)
        model.pointLights = model.pointLights.map { $0.transformed(by: transform) }
        model.hardpoints = model.hardpoints.map { $0.normalized(center: center, yaw: rotation, scale: scale) }
        for i in model.vertices.indices {
            var v = model.vertices[i]
            let p = rotation.act((SIMD3(v.position.x, v.position.y, v.position.z) - center) * scale)
            let n = rotation.act(SIMD3(v.normal.x, v.normal.y, v.normal.z))
            v.position = SIMD4(p, v.position.w)
            v.normal = SIMD4(n, v.normal.w)
            model.vertices[i] = v
        }
    }

    /// Material info common to both loaders.
    struct Material {
        var baseColor = SIMD4<Float>(1, 1, 1, 1)
        var metallic: Float = 0
        var roughness: Float = 0.5
        var emissive: Float = 0
        var accent: Float = 0
        var texture: TextureSource?

        init() {}

        /// Emitters glow in their authored colour: the base colour's hue when the emissive factor is grey (how the
        /// packs author it), or the factor's own hue, which then also tints the base colour. `teamEmissive`
        /// (`armadaTeamEmissive`) glows in the owner's faction accent instead.
        init(name: String?, baseColor: SIMD4<Float>, metallic: Float, roughness: Float, emission: SIMD3<Float>,
             texture: TextureSource?, emissivePulse: Bool = false, teamEmissive: Bool = false) {
            let lower = (name ?? "").lowercased()
            var baseColor = baseColor
            let peak = emission.max()
            if peak > 0, peak - emission.min() > peak * 0.02 {
                let base = max(baseColor.x, max(baseColor.y, baseColor.z))
                let hue = emission / peak * base
                baseColor = SIMD4(hue.x, hue.y, hue.z, baseColor.w)
            }
            self.baseColor = baseColor
            self.metallic = metallic
            self.roughness = roughness
            self.emissive = MeshVertex.emissiveCode(max(peak, lower.contains("glow") ? 1 : 0), pulse: emissivePulse,
                                                    team: teamEmissive)
            self.accent = lower.contains("accent") ? 1 : 0
            self.texture = texture
        }

        func vertex(_ p: SIMD3<Float>, _ n: SIMD3<Float>, _ uv: SIMD2<Float>) -> MeshVertex {
            MeshVertex(position: SIMD4(p, accent), normal: SIMD4(n, emissive),
                       color: SIMD4(SIMD3(baseColor.x, baseColor.y, baseColor.z), roughness),
                       extra: SIMD4(uv.x, uv.y, metallic, 1))
        }
    }

    /// Appends triangles as a part, merging with the previous part when the texture matches.
    static func append(_ triangles: [MeshVertex], texture: TextureSource?, normalMap: ImportedModel.NormalMap? = nil,
                       metallicRoughnessMap: TextureSource? = nil, occlusionMap: ImportedModel.OcclusionMap? = nil,
                       emissiveMap: TextureSource? = nil, textureKey: String?, breakupGroup: String? = nil,
                       to model: inout ImportedModel, keys: inout [String?]) {
        guard !triangles.isEmpty else { return }
        if let last = model.parts.indices.last, keys[last] == textureKey,
           model.parts[last].breakupGroup == breakupGroup,
           model.parts[last].start + model.parts[last].count == model.vertices.count {
            model.parts[last].count += triangles.count
        } else {
            model.parts.append(.init(start: model.vertices.count, count: triangles.count, texture: texture,
                                     normalMap: normalMap, metallicRoughnessMap: metallicRoughnessMap,
                                     occlusionMap: occlusionMap, breakupGroup: breakupGroup, emissiveMap: emissiveMap))
            keys.append(textureKey)
        }
        model.vertices += triangles
    }

    static func faceNormal(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>) -> SIMD3<Float> {
        let n = simd_cross(b - a, c - a)
        let len = simd_length(n)
        return len > 0 ? n / len : SIMD3(0, 1, 0)
    }

    // MARK: Model I/O (USD, OBJ)

    static func loadModelIO(_ url: URL) throws -> ImportedModel {
        let layout = MDLVertexDescriptor()
        layout.attributes[0] = MDLVertexAttribute(name: MDLVertexAttributePosition, format: .float3, offset: 0, bufferIndex: 0)
        layout.attributes[1] = MDLVertexAttribute(name: MDLVertexAttributeNormal, format: .float3, offset: 12, bufferIndex: 0)
        layout.attributes[2] = MDLVertexAttribute(name: MDLVertexAttributeTextureCoordinate, format: .float2,
                                                  offset: 24, bufferIndex: 0)
        layout.layouts[0] = MDLVertexBufferLayout(stride: 32)

        let asset = MDLAsset(url: url, vertexDescriptor: nil, bufferAllocator: nil)
        asset.loadTextures()
        var model = ImportedModel(vertices: [], parts: [])
        var keys: [String?] = []

        for case let mesh as MDLMesh in asset.childObjects(of: MDLMesh.self) {
            if mesh.vertexAttributeData(forAttributeNamed: MDLVertexAttributeNormal) == nil {
                mesh.addNormals(withAttributeNamed: MDLVertexAttributeNormal, creaseThreshold: 0.6)
            }
            mesh.vertexDescriptor = layout // re-lays out into our interleaved format
            let world = MDLTransform.globalTransform(with: mesh, atTime: 0)
            let normalMatrix = simd_transpose(simd_inverse(simd_float3x3(
                SIMD3(world.columns.0.x, world.columns.0.y, world.columns.0.z),
                SIMD3(world.columns.1.x, world.columns.1.y, world.columns.1.z),
                SIMD3(world.columns.2.x, world.columns.2.y, world.columns.2.z))))
            let raw = mesh.vertexBuffers[0].map().bytes
            func read(_ i: Int) -> (SIMD3<Float>, SIMD3<Float>, SIMD2<Float>) {
                let f = raw.advanced(by: i * 32).assumingMemoryBound(to: Float.self)
                let p = world * SIMD4(f[0], f[1], f[2], 1)
                let n = simd_normalize(normalMatrix * SIMD3(f[3], f[4], f[5]))
                return (SIMD3(p.x, p.y, p.z), n.x.isFinite ? n : SIMD3(0, 1, 0), SIMD2(f[6], f[7]))
            }

            for case let sub as MDLSubmesh in mesh.submeshes ?? [] {
                guard sub.geometryType == .triangles else { continue }
                let (material, key) = modelIOMaterial(sub.material)
                let indexData = sub.indexBuffer.map().bytes
                var tris: [MeshVertex] = []
                tris.reserveCapacity(sub.indexCount)
                for k in 0..<sub.indexCount {
                    let index: Int
                    switch sub.indexType {
                    case .uInt8: index = Int(indexData.load(fromByteOffset: k, as: UInt8.self))
                    case .uInt16: index = Int(indexData.load(fromByteOffset: k * 2, as: UInt16.self))
                    default: index = Int(indexData.load(fromByteOffset: k * 4, as: UInt32.self))
                    }
                    let (p, n, uv) = read(index)
                    // USD/OBJ texture space has v up; Metal samples with v down.
                    tris.append(material.vertex(p, n, SIMD2(uv.x, 1 - uv.y)))
                }
                append(tris, texture: material.texture, textureKey: key, to: &model, keys: &keys)
            }
        }
        return model
    }

    private static func modelIOMaterial(_ m: MDLMaterial?) -> (Material, String?) {
        guard let m else { return (Material(), nil) }
        func float(_ semantic: MDLMaterialSemantic, _ fallback: Float) -> Float {
            guard let p = m.property(with: semantic) else { return fallback }
            return p.type == .float ? p.floatValue : fallback
        }
        var color = SIMD4<Float>(1, 1, 1, 1)
        var texture: TextureSource?
        var key: String?
        if let p = m.property(with: .baseColor) {
            switch p.type {
            case .float3: color = SIMD4(p.float3Value, 1)
            case .float4: color = p.float4Value
            case .color:
                if let c = p.color, let comps = c.components, c.numberOfComponents >= 3 {
                    color = SIMD4(Float(comps[0]), Float(comps[1]), Float(comps[2]), 1)
                }
            case .texture:
                if let t = p.textureSamplerValue?.texture {
                    texture = .modelIO(t)
                    key = "mdl:\(ObjectIdentifier(t).hashValue)"
                }
            case .string, .URL:
                if let u = p.urlValue {
                    texture = .file(u)
                    key = u.path
                }
            default: break
            }
        }
        var emission = SIMD3<Float>(0, 0, 0)
        if let p = m.property(with: .emission) {
            if p.type == .float3 { emission = p.float3Value }
            if p.type == .float { emission = SIMD3(repeating: p.floatValue) }
        }
        let material = Material(name: m.name, baseColor: color, metallic: float(.metallic, 0),
                                roughness: float(.roughness, 0.5), emission: emission, texture: texture)
        return (material, key)
    }
}

// MARK: - glTF 2.0

/// Minimal glTF 2.0 / GLB reader: triangle primitives, node transforms, PBR metallic-roughness
/// factors, base-colour textures and tangent-space normal maps on TEXCOORD_0.
enum GLTFLoader {
    struct Document: Decodable {
        struct Scene: Decodable { var nodes: [Int]? }
        struct Node: Decodable {
            struct Extensions: Decodable {
                struct LightRef: Decodable { var light: Int }
                var KHR_lights_punctual: LightRef?
            }

            var name: String?
            var mesh: Int?
            var children: [Int]?
            var matrix: [Float]?
            var translation: [Float]?
            var rotation: [Float]?
            var scale: [Float]?
            var extensions: Extensions?
        }
        struct Mesh: Decodable {
            struct Primitive: Decodable {
                var attributes: [String: Int]
                var indices: Int?
                var material: Int?
                var mode: Int?
            }
            var primitives: [Primitive]
        }
        struct Accessor: Decodable {
            var bufferView: Int?
            var byteOffset: Int?
            var componentType: Int
            var normalized: Bool?
            var count: Int
            var type: String
        }
        struct BufferView: Decodable {
            var buffer: Int
            var byteOffset: Int?
            var byteLength: Int
            var byteStride: Int?
        }
        struct Buffer: Decodable { var uri: String?; var byteLength: Int }
        struct TextureRef: Decodable { var index: Int; var texCoord: Int? }
        struct Material: Decodable {
            struct NormalRef: Decodable { var index: Int; var texCoord: Int?; var scale: Float? }
            struct OcclusionRef: Decodable { var index: Int; var texCoord: Int?; var strength: Float? }
            struct PBR: Decodable {
                var baseColorFactor: [Float]?
                var baseColorTexture: TextureRef?
                var metallicFactor: Float?
                var roughnessFactor: Float?
                var metallicRoughnessTexture: TextureRef?
            }
            var name: String?
            var pbrMetallicRoughness: PBR?
            var emissiveFactor: [Float]?
            var emissiveTexture: TextureRef?
            var normalTexture: NormalRef?
            var occlusionTexture: OcclusionRef?
            struct Extras: Decodable { var armadaEmissivePulse: Bool?; var armadaTeamEmissive: Bool? }
            var extras: Extras?

            enum CodingKeys: String, CodingKey {
                case name, pbrMetallicRoughness, emissiveFactor, emissiveTexture, normalTexture, occlusionTexture, extras
            }

            init(from decoder: Decoder) throws {
                let fields = try decoder.container(keyedBy: CodingKeys.self)
                name = try fields.decodeIfPresent(String.self, forKey: .name)
                pbrMetallicRoughness = try fields.decodeIfPresent(PBR.self, forKey: .pbrMetallicRoughness)
                emissiveFactor = try fields.decodeIfPresent([Float].self, forKey: .emissiveFactor)
                emissiveTexture = try? fields.decodeIfPresent(TextureRef.self, forKey: .emissiveTexture)
                normalTexture = try fields.decodeIfPresent(NormalRef.self, forKey: .normalTexture)
                occlusionTexture = try fields.decodeIfPresent(OcclusionRef.self, forKey: .occlusionTexture)
                extras = try? fields.decode(Extras.self, forKey: .extras)
            }
        }
        struct Texture: Decodable { var source: Int? }
        struct Image: Decodable { var uri: String?; var bufferView: Int?; var mimeType: String? }
        struct Extensions: Decodable {
            struct PunctualLights: Decodable {
                struct Light: Decodable {
                    var type: String
                    var color: [Float]?
                    var intensity: Float?
                    var range: Float?
                }
                var lights: [Light]
            }
            var KHR_lights_punctual: PunctualLights?
        }

        var scene: Int?
        var scenes: [Scene]?
        var nodes: [Node]?
        var meshes: [Mesh]?
        var accessors: [Accessor]?
        var bufferViews: [BufferView]?
        var buffers: [Buffer]?
        var materials: [Material]?
        var textures: [Texture]?
        var images: [Image]?
        var extensions: Extensions?
    }

    static func load(_ url: URL) throws -> ImportedModel {
        let data = try Data(contentsOf: url)
        var json = data
        var binChunk: Data?
        if data.count >= 12, data.prefix(4) == Data("glTF".utf8) {
            (json, binChunk) = try splitGLB(data)
        }
        let doc: Document
        do {
            doc = try JSONDecoder().decode(Document.self, from: json)
        } catch {
            throw ModelImportError.invalid("glTF JSON: \(error)")
        }
        let buffers = try (doc.buffers ?? []).enumerated().map { i, b -> Data in
            if let uri = b.uri { return try resolve(uri: uri, relativeTo: url) }
            guard i == 0, let binChunk else { throw ModelImportError.invalid("buffer \(i) has no data") }
            return binChunk
        }

        func view(_ index: Int) throws -> (Data, stride: Int?) {
            guard let v = doc.bufferViews?[safe: index], let buffer = buffers[safe: v.buffer] else {
                throw ModelImportError.invalid("bad bufferView \(index)")
            }
            let start = v.byteOffset ?? 0
            guard start + v.byteLength <= buffer.count else { throw ModelImportError.invalid("bufferView \(index) out of range") }
            return (buffer.subdata(in: start..<(start + v.byteLength)), v.byteStride)
        }

        /// Reads an accessor as rows of floats (or integer indices converted to Float).
        func floats(_ index: Int) throws -> [[Float]] {
            guard let a = doc.accessors?[safe: index], let viewIndex = a.bufferView else {
                throw ModelImportError.invalid("bad accessor \(index)")
            }
            let width = ["SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16][a.type] ?? 1
            let componentSize = [5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4][a.componentType] ?? 4
            let (bytes, stride) = try view(viewIndex)
            let rowStride = stride ?? width * componentSize
            let base = a.byteOffset ?? 0
            guard a.count == 0 || base + (a.count - 1) * rowStride + width * componentSize <= bytes.count else {
                throw ModelImportError.invalid("accessor \(index) out of range")
            }
            return bytes.withUnsafeBytes { raw in
                (0..<a.count).map { row in
                    (0..<width).map { c -> Float in
                        let o = base + row * rowStride + c * componentSize
                        switch a.componentType {
                        case 5126: return raw.loadUnaligned(fromByteOffset: o, as: Float.self)
                        case 5125: return Float(raw.loadUnaligned(fromByteOffset: o, as: UInt32.self))
                        case 5123:
                            let v = Float(raw.loadUnaligned(fromByteOffset: o, as: UInt16.self))
                            return a.normalized == true ? v / 65535 : v
                        case 5121:
                            let v = Float(raw.loadUnaligned(fromByteOffset: o, as: UInt8.self))
                            return a.normalized == true ? v / 255 : v
                        default: return 0
                        }
                    }
                }
            }
        }

        func textureSource(_ index: Int?) -> (image: Int, texture: TextureSource)? {
            guard let index, let source = doc.textures?[safe: index]?.source,
                  let image = doc.images?[safe: source] else { return nil }
            if let uri = image.uri {
                if uri.hasPrefix("data:") {
                    guard let data = try? resolve(uri: uri, relativeTo: url) else { return nil }
                    return (source, .encoded(data))
                }
                let dir = url.deletingLastPathComponent().standardizedFileURL
                let file = dir.appendingPathComponent(uri.removingPercentEncoding ?? uri).standardizedFileURL
                guard file.path.hasPrefix(dir.path.hasSuffix("/") ? dir.path : dir.path + "/") else { return nil }
                return (source, .file(file))
            }
            if let bv = image.bufferView, let (bytes, _) = try? view(bv) {
                return (source, .encoded(bytes))
            }
            return nil
        }

        func material(_ index: Int?, hasUVs: Bool) -> (
            key: String?, properties: ModelImporter.Material, normal: ImportedModel.NormalMap?,
            metallicRoughness: TextureSource?, occlusion: ImportedModel.OcclusionMap?, emissive: TextureSource?
        ) {
            guard let index, let m = doc.materials?[safe: index] else {
                return (nil, ModelImporter.Material(), nil, nil, nil, nil)
            }
            let f = m.pbrMetallicRoughness?.baseColorFactor ?? [1, 1, 1, 1]
            let base = textureSource(m.pbrMetallicRoughness?.baseColorTexture?.index)
            var key = base.map { "image:\($0.image)" }
            var normalMap: ImportedModel.NormalMap?
            if hasUVs, let ref = m.normalTexture, (ref.texCoord ?? 0) == 0,
               let normal = textureSource(ref.index) {
                let scale = ref.scale ?? 1
                normalMap = .init(texture: normal.texture, scale: scale)
                key = "\(key ?? "")/normal:\(normal.image)@\(scale)"
            }
            var metallicRoughnessMap: TextureSource?
            if hasUVs, let ref = m.pbrMetallicRoughness?.metallicRoughnessTexture, (ref.texCoord ?? 0) == 0,
               let surface = textureSource(ref.index) {
                metallicRoughnessMap = surface.texture
                key = "\(key ?? "")/metallicRoughness:\(surface.image)"
            }
            var occlusionMap: ImportedModel.OcclusionMap?
            if hasUVs, let ref = m.occlusionTexture, (ref.texCoord ?? 0) == 0,
               let occlusion = textureSource(ref.index) {
                let strength = max(0, min(1, ref.strength ?? 1))
                occlusionMap = .init(texture: occlusion.texture, strength: strength)
                key = "\(key ?? "")/occlusion:\(occlusion.image)@\(strength)"
            }
            var emissiveMap: TextureSource?
            if hasUVs, let ref = m.emissiveTexture, (ref.texCoord ?? 0) == 0, let emissive = textureSource(ref.index) {
                emissiveMap = emissive.texture
                key = "\(key ?? "")/emissive:\(emissive.image)"
            }
            // glTF: a material with an emissive texture and no factor emits the texture as is.
            let e = m.emissiveFactor ?? (emissiveMap == nil ? [0, 0, 0] : [1, 1, 1])
            let mat = ModelImporter.Material(
                name: m.name, baseColor: SIMD4(f[safe: 0] ?? 1, f[safe: 1] ?? 1, f[safe: 2] ?? 1, f[safe: 3] ?? 1),
                metallic: m.pbrMetallicRoughness?.metallicFactor ?? 1,
                roughness: m.pbrMetallicRoughness?.roughnessFactor ?? 1,
                emission: SIMD3(e[safe: 0] ?? 0, e[safe: 1] ?? 0, e[safe: 2] ?? 0), texture: base?.texture,
                emissivePulse: m.extras?.armadaEmissivePulse == true,
                teamEmissive: m.extras?.armadaTeamEmissive == true)
            return (key, mat, normalMap, metallicRoughnessMap, occlusionMap, emissiveMap)
        }

        var model = ImportedModel(vertices: [], parts: [])
        var keys: [String?] = []

        func visit(_ nodeIndex: Int, parent: float4x4, depth: Int) throws {
            guard depth < 64, let node = doc.nodes?[safe: nodeIndex] else { return }
            let world = parent * localMatrix(node)
            if let name = node.name, let hardpoint = ModelHardpoint(name: name, transform: world) {
                model.hardpoints.append(hardpoint)
            }
            if let ref = node.extensions?.KHR_lights_punctual?.light,
               let light = doc.extensions?.KHR_lights_punctual?.lights[safe: ref], light.type == "point",
               let range = light.range, range > 0, range.isFinite {
                let p = world.columns.3
                let rgb = light.color ?? [1, 1, 1]
                let intensity = light.intensity ?? 1
                if p.x.isFinite, p.y.isFinite, p.z.isFinite, intensity.isFinite, intensity > 0,
                   rgb.count == 3, rgb.allSatisfy({ $0 >= 0 && $0.isFinite }) {
                    // Node scaling affects the location only. The entire asset is converted
                    // to the game's distance units later, alongside the mesh.
                    model.pointLights.append(ModelPointLight(position: SIMD3(p.x, p.y, p.z), range: range,
                                                             color: SIMD3(rgb[0], rgb[1], rgb[2]), intensity: intensity))
                }
            }
            let normalMatrix = simd_transpose(simd_inverse(simd_float3x3(
                SIMD3(world.columns.0.x, world.columns.0.y, world.columns.0.z),
                SIMD3(world.columns.1.x, world.columns.1.y, world.columns.1.z),
                SIMD3(world.columns.2.x, world.columns.2.y, world.columns.2.z))))
            if let meshIndex = node.mesh, let mesh = doc.meshes?[safe: meshIndex] {
                let prefix = "armada:breakup:"
                let group = node.name.flatMap { name in
                    name.hasPrefix(prefix) && name.count > prefix.count ? String(name.dropFirst(prefix.count)) : nil
                }
                for prim in mesh.primitives where (prim.mode ?? 4) == 4 {
                    guard let posIndex = prim.attributes["POSITION"] else { continue }
                    let positions = try floats(posIndex).map { r -> SIMD3<Float> in
                        let p = world * SIMD4(r[0], r[1], r[2], 1)
                        return SIMD3(p.x, p.y, p.z)
                    }
                    let normals = try prim.attributes["NORMAL"].map { try floats($0).map { r in
                        simd_normalize(normalMatrix * SIMD3(r[0], r[1], r[2]))
                    } }
                    let uvs = try prim.attributes["TEXCOORD_0"].map { try floats($0).map { SIMD2($0[0], $0[1]) } }
                    let indices = try prim.indices.map { try floats($0).map { Int($0[0]) } } ?? Array(positions.indices)
                    let surface = material(prim.material, hasUVs: uvs != nil)

                    var tris: [MeshVertex] = []
                    tris.reserveCapacity(indices.count)
                    var k = 0
                    while k + 2 < indices.count {
                        let ids = [indices[k], indices[k + 1], indices[k + 2]]
                        k += 3
                        guard ids.allSatisfy({ positions.indices.contains($0) }) else { continue }
                        let flat = ModelImporter.faceNormal(positions[ids[0]], positions[ids[1]], positions[ids[2]])
                        for i in ids {
                            let n = normals?[safe: i] ?? flat
                            tris.append(surface.properties.vertex(positions[i], n.x.isFinite ? n : flat,
                                                                  uvs?[safe: i] ?? .zero))
                        }
                    }
                    ModelImporter.append(tris, texture: surface.properties.texture, normalMap: surface.normal,
                                         metallicRoughnessMap: surface.metallicRoughness,
                                         occlusionMap: surface.occlusion, emissiveMap: surface.emissive,
                                         textureKey: surface.key, breakupGroup: group,
                                         to: &model, keys: &keys)
                }
            }
            for child in node.children ?? [] { try visit(child, parent: world, depth: depth + 1) }
        }

        let roots: [Int]
        if let sceneRoots = doc.scenes?[safe: doc.scene ?? 0]?.nodes {
            roots = sceneRoots
        } else {
            let nodes = doc.nodes ?? []
            let children = Set(nodes.flatMap { $0.children ?? [] })
            roots = nodes.indices.filter { !children.contains($0) }
        }
        for root in roots { try visit(root, parent: matrix_identity_float4x4, depth: 0) }
        return model
    }

    private static func localMatrix(_ node: Document.Node) -> float4x4 {
        if let m = node.matrix, m.count == 16 {
            return float4x4(SIMD4(m[0], m[1], m[2], m[3]), SIMD4(m[4], m[5], m[6], m[7]),
                            SIMD4(m[8], m[9], m[10], m[11]), SIMD4(m[12], m[13], m[14], m[15]))
        }
        var result = matrix_identity_float4x4
        if let t = node.translation, t.count == 3 {
            result.columns.3 = SIMD4(t[0], t[1], t[2], 1)
        }
        if let r = node.rotation, r.count == 4 {
            result = result * float4x4(simd_quatf(ix: r[0], iy: r[1], iz: r[2], r: r[3]))
        }
        if let s = node.scale, s.count == 3 {
            result = result * float4x4(diagonal: SIMD4(s[0], s[1], s[2], 1))
        }
        return result
    }

    private static func splitGLB(_ data: Data) throws -> (Data, Data?) {
        func u32(_ o: Int) -> Int { Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: o, as: UInt32.self) }) }
        var offset = 12
        var json: Data?
        var bin: Data?
        while offset + 8 <= data.count {
            let length = u32(offset), type = u32(offset + 4)
            let start = offset + 8
            guard start + length <= data.count else { throw ModelImportError.invalid("truncated GLB chunk") }
            let chunk = data.subdata(in: start..<(start + length))
            if type == 0x4E4F_534A { json = chunk }       // "JSON"
            else if type == 0x004E_4942 { bin = chunk }   // "BIN\0"
            offset = start + length
        }
        guard let json else { throw ModelImportError.invalid("GLB has no JSON chunk") }
        return (json, bin)
    }

    private static func resolve(uri: String, relativeTo url: URL) throws -> Data {
        if uri.hasPrefix("data:") {
            guard let comma = uri.firstIndex(of: ","), uri[..<comma].hasSuffix(";base64"),
                  let data = Data(base64Encoded: String(uri[uri.index(after: comma)...])) else {
                throw ModelImportError.invalid("unsupported data URI")
            }
            return data
        }
        let file = url.deletingLastPathComponent().appendingPathComponent(uri.removingPercentEncoding ?? uri)
        // Keep references inside the pack: no escaping via "..".
        guard file.standardizedFileURL.path.hasPrefix(url.deletingLastPathComponent().standardizedFileURL.path) else {
            throw ModelImportError.invalid("buffer URI escapes the model's folder: \(uri)")
        }
        return try Data(contentsOf: file)
    }
}

extension Array {
    subscript(safe index: Int) -> Element? { indices.contains(index) ? self[index] : nil }
}
