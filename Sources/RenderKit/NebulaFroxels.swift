import Metal
import simd

/// Experimental frustum-aligned fog. Each cell stores scattering per unit extinction and extinction
/// per world unit. Lighting history is reprojected before integrating front-to-back along each ray.
final class NebulaFroxels {
    static let grid = MTLSize(width: 160, height: 90, depth: 64)
    static let noiseSize = 96

    final class History {
        fileprivate var injection: [MTLTexture] = []
        fileprivate var integrated: MTLTexture?
        fileprivate var previous: SIMD4<Float> = .zero
        fileprivate var seed: Float?
        fileprivate var frame: UInt32 = 0

        func invalidate() { seed = nil }
    }

    private let device: MTLDevice
    private let noise: MTLTexture
    let empty: MTLTexture
    private var noiseSeed: Float?
    private var bakePipeline: MTLComputePipelineState!
    private var injectPipeline: MTLComputePipelineState!
    private var integratePipeline: MTLComputePipelineState!

    /// The compute pipelines, built apart from `use` so the renderer can build a whole set before committing any.
    struct Pipelines {
        var bake, inject, integrate: MTLComputePipelineState
    }

    init(device: MTLDevice) throws {
        self.device = device
        let noiseSize = Self.noiseSize
        noise = try Self.texture(device, "Nebula density noise", format: .rgba8Unorm,
                                 size: MTLSize(width: noiseSize, height: noiseSize, depth: noiseSize))
        empty = try Self.texture(device, "Inactive nebula", size: MTLSize(width: 1, height: 1, depth: 1))
    }

    private static func texture(_ device: MTLDevice, _ label: String, format: MTLPixelFormat = .rgba16Float,
                                size: MTLSize) throws -> MTLTexture {
        let d = MTLTextureDescriptor()
        d.textureType = .type3D
        d.pixelFormat = format
        d.width = size.width
        d.height = size.height
        d.depth = size.depth
        d.storageMode = .private
        d.usage = [.shaderRead, .shaderWrite]
        guard let result = device.makeTexture(descriptor: d) else { throw RendererError.pipeline("Could not allocate \(label)") }
        result.label = label
        return result
    }

    static func makePipelines(device: MTLDevice, library: MTLLibrary) throws -> Pipelines {
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else { throw RendererError.pipeline("Missing \(name)") }
            return try device.makeComputePipelineState(function: function)
        }
        return Pipelines(bake: try pipeline("nebula_noise"), inject: try pipeline("nebula_inject"),
                         integrate: try pipeline("nebula_integrate"))
    }

    func use(_ pipelines: Pipelines) {
        bakePipeline = pipelines.bake
        injectPipeline = pipelines.inject
        integratePipeline = pipelines.integrate
        noiseSeed = nil
    }

    func encode(_ commands: MTLCommandBuffer, history: History, seed: Float, range: SIMD4<Float>,
                reset: Bool, uniforms: MTLBuffer, hazards: [HazardVolume], clusters: LightClusters,
                lights: MTLBuffer, counts: MTLBuffer, indices: MTLBuffer, shadow: MTLTexture) -> MTLTexture? {
        if history.injection.isEmpty {
            do {
                let first = try Self.texture(device, "Nebula injection A", size: Self.grid)
                let second = try Self.texture(device, "Nebula injection B", size: Self.grid)
                history.integrated = try Self.texture(device, "Integrated nebula", size: Self.grid)
                history.injection = [first, second]
            } catch { return nil }
        }

        let rebake = noiseSeed != seed
        if rebake {
            guard let e = commands.makeComputeCommandEncoder() else { return nil }
            e.label = "Bake nebula density"
            var mapSeed = seed
            e.setBytes(&mapSeed, length: MemoryLayout<Float>.stride, index: 0)
            e.setTexture(noise, index: 0)
            e.setComputePipelineState(bakePipeline)
            let size = Self.noiseSize
            e.dispatchThreads(MTLSize(width: size, height: size, depth: size),
                              threadsPerThreadgroup: MTLSize(width: 8, height: 4, depth: 2))
            e.endEncoding()
            noiseSeed = seed
        }

        guard let integrated = history.integrated, let inject = commands.makeComputeCommandEncoder() else { return nil }
        let index = Int(history.frame & 1)
        let current = history.injection[index]
        let previous = history.injection[1 - index]
        var historyParams = history.previous
        historyParams.z = Float(history.frame % 32)
        historyParams.w = (!rebake && !reset && history.seed == seed) ? 1 : 0
        var clusterParams = clusters
        inject.label = "Nebula density and lighting"
        inject.setComputePipelineState(injectPipeline)
        inject.setBuffer(uniforms, offset: 0, index: 0)
        hazards.withUnsafeBytes { inject.setBytes($0.baseAddress!, length: $0.count, index: 1) }
        inject.setBytes(&clusterParams, length: MemoryLayout<LightClusters>.stride, index: 2)
        inject.setBuffer(lights, offset: 0, index: 3)
        inject.setBuffer(counts, offset: 0, index: 4)
        inject.setBuffer(indices, offset: 0, index: 5)
        inject.setBytes(&historyParams, length: MemoryLayout<SIMD4<Float>>.stride, index: 6)
        inject.setTexture(noise, index: 0)
        inject.setTexture(previous, index: 1)
        inject.setTexture(shadow, index: 2)
        inject.setTexture(current, index: 3)
        inject.dispatchThreads(Self.grid, threadsPerThreadgroup: MTLSize(width: 8, height: 4, depth: 1))
        inject.endEncoding()

        guard let integrate = commands.makeComputeCommandEncoder() else { return nil }
        integrate.label = "Integrate nebula"
        integrate.setComputePipelineState(integratePipeline)
        integrate.setBuffer(uniforms, offset: 0, index: 0)
        integrate.setTexture(current, index: 0)
        integrate.setTexture(integrated, index: 1)
        integrate.dispatchThreads(MTLSize(width: Self.grid.width, height: Self.grid.height, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 8, height: 4, depth: 1))
        integrate.endEncoding()
        history.frame &+= 1
        history.previous = range
        history.seed = seed
        return integrated
    }
}
