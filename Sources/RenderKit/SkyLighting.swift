import Metal
import simd

/// The sky baked once per map. Everything in the sky that depends only on view direction is baked: the backdrop's
/// gas, and image-based lighting for hulls, so they reflect this map's own nebula, moon or planet. The baked
/// textures are:
/// - **Gas cubemap:** the backdrop's expensive fbm emission and dust, sampled per pixel instead of computed.
/// - **Environment cubemap:** gas plus the lit moon or planet (no stars, no sun), with a full mip chain.
/// - **Prefiltered cubemap:** the environment convolved with GGX, one roughness per mip (split-sum).
/// - **Irradiance cubemap:** cosine-weighted diffuse light.
/// - **BRDF table:** the split-sum environment BRDF, baked once.
/// - **Atmosphere tables:** transmittance and higher-order scattering for spherical sky bodies.
/// It rebakes when the seed, lighting or planet changes (a new map), or after a shader reload.
final class SkyLighting {
    static let gasSize = 1024
    static let environmentSize = 256
    static let prefilteredSize = 128
    static let prefilteredMips = 6
    static let irradianceSize = 16
    static let brdfSize = 64

    struct Key: Equatable {
        var seed: Float
        var lighting: SceneLighting
        var planet: SIMD4<Float>
        var sky: SceneSky
    }

    struct Pipelines {
        var gas: MTLRenderPipelineState
        var environment: MTLRenderPipelineState
        var prefilter: MTLRenderPipelineState
        var irradiance: MTLRenderPipelineState
        var brdf: MTLRenderPipelineState
        var transmittance: MTLRenderPipelineState
        var multipleScattering: MTLRenderPipelineState
    }

    let gas: MTLTexture
    let environment: MTLTexture
    let prefiltered: MTLTexture
    let irradiance: MTLTexture
    let brdf: MTLTexture
    let transmittance: MTLTexture
    let multipleScattering: MTLTexture

    var pipelines: Pipelines? {
        didSet { bakedKey = nil; brdfBaked = false }
    }
    private var bakedKey: Key?
    private var brdfBaked = false

    init(device: MTLDevice) throws {
        func cube(_ label: String, size: Int, mipmapped: Bool, mips: Int? = nil) throws -> MTLTexture {
            let d = MTLTextureDescriptor.textureCubeDescriptor(pixelFormat: .rgba16Float, size: size, mipmapped: mipmapped)
            if let mips { d.mipmapLevelCount = mips }
            d.usage = [.renderTarget, .shaderRead]
            d.storageMode = .private
            guard let t = device.makeTexture(descriptor: d) else { throw RendererError.pipeline("Could not allocate \(label)") }
            t.label = label
            return t
        }
        gas = try cube("Sky gas", size: Self.gasSize, mipmapped: false)
        environment = try cube("Sky environment", size: Self.environmentSize, mipmapped: true)
        prefiltered = try cube("Sky prefiltered", size: Self.prefilteredSize, mipmapped: true, mips: Self.prefilteredMips)
        irradiance = try cube("Sky irradiance", size: Self.irradianceSize, mipmapped: false)
        func table(_ label: String, format: MTLPixelFormat, width: Int, height: Int) throws -> MTLTexture {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width,
                                                            height: height, mipmapped: false)
            d.usage = [.renderTarget, .shaderRead]
            d.storageMode = .private
            guard let texture = device.makeTexture(descriptor: d) else { throw RendererError.pipeline("Could not allocate \(label)") }
            texture.label = label
            return texture
        }
        brdf = try table("Environment BRDF", format: .rg16Float, width: Self.brdfSize, height: Self.brdfSize)
        transmittance = try table("Atmosphere transmittance", format: .rgba16Float, width: 256, height: 64)
        multipleScattering = try table("Atmosphere multiple scattering", format: .rgba16Float, width: 32, height: 32)
    }

    /// Whether `key` needs a new bake. Exposed for tests and diagnostics.
    func needsBake(_ key: Key) -> Bool { bakedKey != key || !brdfBaked }

    /// Encodes whatever needs baking into `commands`, ahead of the frame's scene pass. `uniforms` holds the frame's
    /// FrameUniforms (seed, star and planet).
    func bake(_ commands: MTLCommandBuffer, uniforms: MTLBuffer, sampler: MTLSamplerState, key: Key) {
        guard let pipelines, needsBake(key) else { return }
        func pass(_ label: String, _ target: MTLTexture, face: Int = 0, level: Int = 0, _ pipeline: MTLRenderPipelineState,
                  roughness: Float = 0, source: MTLTexture? = nil, atmosphere: Bool = false) {
            let d = MTLRenderPassDescriptor()
            d.colorAttachments[0].texture = target
            d.colorAttachments[0].slice = face
            d.colorAttachments[0].level = level
            d.colorAttachments[0].loadAction = .dontCare
            d.colorAttachments[0].storeAction = .store
            guard let e = commands.makeRenderCommandEncoder(descriptor: d) else { return }
            e.label = label
            e.setRenderPipelineState(pipeline)
            var params = SIMD4<Float>(Float(face), roughness, Float(source?.width ?? 0), Float(source?.mipmapLevelCount ?? 0))
            e.setFragmentBytes(&params, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
            e.setFragmentBuffer(uniforms, offset: 0, index: 2)
            if let source { e.setFragmentTexture(source, index: 0) }
            if atmosphere {
                e.setFragmentTexture(transmittance, index: 1)
                e.setFragmentTexture(multipleScattering, index: 2)
            }
            e.setFragmentSamplerState(sampler, index: 0)
            e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            e.endEncoding()
        }
        if !brdfBaked {
            pass("Bake environment BRDF", brdf, pipelines.brdf)
            brdfBaked = true
        }
        guard bakedKey != key else { return }
        pass("Bake atmosphere transmittance", transmittance, pipelines.transmittance)
        pass("Bake atmosphere multiple scattering", multipleScattering, pipelines.multipleScattering, source: transmittance)
        for face in 0..<6 {
            pass("Bake sky gas \(face)", gas, face: face, pipelines.gas, atmosphere: true)
            pass("Bake sky environment \(face)", environment, face: face, pipelines.environment, atmosphere: true)
        }
        if let blit = commands.makeBlitCommandEncoder() {
            blit.label = "Sky environment mips"
            blit.generateMipmaps(for: environment)
            blit.endEncoding()
        }
        for level in 0..<Self.prefilteredMips {
            let roughness = Float(level) / Float(Self.prefilteredMips - 1)
            for face in 0..<6 {
                pass("Prefilter sky \(level).\(face)", prefiltered, face: face, level: level, pipelines.prefilter,
                     roughness: roughness, source: environment)
            }
        }
        for face in 0..<6 {
            pass("Sky irradiance \(face)", irradiance, face: face, pipelines.irradiance, source: environment)
        }
        bakedKey = key
    }
}
