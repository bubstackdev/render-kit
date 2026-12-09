import Foundation
@preconcurrency import Metal
import MetalFX
import MetalKit
import QuartzCore
import simd

public enum RendererError: Error, CustomStringConvertible {
    case noShaderSource
    case pipeline(String)
    /// The device refused a texture, buffer or MetalFX scaler.
    case allocation(String)
    /// The device can't render this anti-aliasing mode.
    case unsupported(String)

    public var description: String {
        switch self {
        case .noShaderSource: "Main.metal is missing from the bundle"
        case let .pipeline(message): "pipeline: \(message)"
        case let .allocation(what): "could not allocate \(what)"
        case let .unsupported(what): "unsupported: \(what)"
        }
    }
}

/// How the scene is anti-aliased. The renderer's pipelines and targets are always built for the same one.
public struct Antialiasing: Equatable, Sendable {
    /// MetalFX temporal anti-aliasing and upscaling; the scene rasterizes with one sample.
    public var temporal: Bool
    /// Raster samples per pixel: 1 (off or temporal), 2 or 4 (MSAA).
    public var samples: Int

    public init(temporal: Bool, samples: Int) {
        self.temporal = temporal
        self.samples = temporal ? 1 : samples
    }

    /// The next cheaper mode to fall back to when this one can't be allocated, or nil at the cheapest.
    var cheaper: Antialiasing? {
        if temporal { return Antialiasing(temporal: false, samples: 1) }
        return samples > 1 ? Antialiasing(temporal: false, samples: samples / 2) : nil
    }
}

/// Per-frame upload buffers for one in-flight frame slot.
private struct FrameBuffers {
    var uniforms: MTLBuffer
    var ships: MTLBuffer?
    var prevModels: MTLBuffer?
    var hullScars: MTLBuffer?
    var decals: MTLBuffer?
    var shields: MTLBuffer?
    var beams: MTLBuffer?
    var sprites: MTLBuffer?
    var particleBursts: MTLBuffer?
    var lights: MTLBuffer?
    var viewLights: MTLBuffer?
}

/// Matches `LightClusters` in Main.metal.
struct LightClusters {
    var view: float4x4
    var frustum: SIMD4<Float>
    var grid: SIMD4<UInt32>
    var screen: SIMD4<Float>

    static let slices = 24
    static let maxLightsPerCluster = 128

    /// Depth slices run exponentially over the range the camera looks at, a quarter of its distance to four times
    /// it: nearer fragments use the first slice, farther ones the last. Fixed over the whole view distance, slices
    /// near the battle were hundreds of units deep and overflowed in dense fights.
    static func depthRange(cameraDistance: Float) -> (near: Float, far: Float) {
        let near = max(4, cameraDistance * 0.25)
        return (near, max(near * 4, cameraDistance * 4))
    }

    /// Tiles of 32 pixels.
    static func tileSize(width: Int) -> Int { 32 }

    init(view: float4x4, halfHeight: Float, aspect: Float, renderSize: SIMD2<Int>, cameraDistance: Float, lights: Int) {
        let tile = Self.tileSize(width: renderSize.x)
        let (near, far) = Self.depthRange(cameraDistance: cameraDistance)
        self.view = view
        frustum = SIMD4(halfHeight * aspect, halfHeight, near, far)
        grid = SIMD4(UInt32((renderSize.x + tile - 1) / tile), UInt32((renderSize.y + tile - 1) / tile),
                     UInt32(Self.slices), UInt32(lights))
        screen = SIMD4(Float(tile), Float(Self.slices) / log(far / near), Float(renderSize.x),
                       Float(renderSize.y))
    }

    var clusterCount: Int { Int(grid.x * grid.y * grid.z) }

    /// The cluster a fragment at `pixel` (render pixels), `depth` units in front of the camera, reads: as
    /// `lightCluster` in Main.metal.
    func cluster(pixel: SIMD2<Float>, depth: Float) -> Int {
        let slice = depth <= frustum.z ? 0 : min(Int(log(depth / frustum.z) * screen.y), Int(grid.z) - 1)
        let tx = min(Int(pixel.x / screen.x), Int(grid.x) - 1), ty = min(Int(pixel.y / screen.x), Int(grid.y) - 1)
        return (slice * Int(grid.y) + ty) * Int(grid.x) + tx
    }

    /// Lists each cluster's lights. `viewLights`: each light's view-space centre and range, most influential first.
    func encode(_ commands: MTLCommandBuffer, pipeline: MTLComputePipelineState, viewLights: MTLBuffer,
                counts: MTLBuffer, indices: MTLBuffer, busiest: MTLBuffer) {
        guard let encoder = commands.makeComputeCommandEncoder() else { return }
        encoder.label = "Light clusters"
        encoder.setComputePipelineState(pipeline)
        var params = self
        encoder.setBytes(&params, length: MemoryLayout<LightClusters>.stride, index: 0)
        encoder.setBuffer(viewLights, offset: 0, index: 1)
        encoder.setBuffer(counts, offset: 0, index: 2)
        encoder.setBuffer(indices, offset: 0, index: 3)
        encoder.setBuffer(busiest, offset: 0, index: 4)
        // One 32-thread group per tile: one thread per depth slice (slices <= 32).
        encoder.dispatchThreadgroups(MTLSize(width: Int(grid.x), height: Int(grid.y), depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
    }
}

/// Offscreen targets for one output, and the temporal history that goes with them. `targetSize` is the scene's
/// render size; `hdr` is output-sized with temporal upscaling and render-sized without.
private final class RenderTargets {
    var targetSize = SIMD2<Int>(0, 0)
    var outputTargetSize = SIMD2<Int>(0, 0)
    var msaaColor: MTLTexture?
    var msaaDepth: MTLTexture!
    var sceneColor: MTLTexture?
    var sceneDepth: MTLTexture?
    /// Each pixel's distance from the camera (sky = 1e6), resolved and kept after the scene pass so later passes
    /// can read depth. With MSAA the scene draws into `msaaLinearDepth` and resolves here.
    var linearDepth: MTLTexture!
    var msaaLinearDepth: MTLTexture?
    var motionTarget: MTLTexture!
    var msaaMotion: MTLTexture?
    var reactiveTarget: MTLTexture!
    var hdr: MTLTexture!
    var bloomMips: [MTLTexture] = []
    /// Per cluster: how many lights touch it, and their indices (`LightClusters.maxLightsPerCluster` each).
    var clusterCounts: MTLBuffer?
    var clusterLights: MTLBuffer?
    var temporalScaler: MTLFXTemporalScaler?
    /// What the targets were built for; nil until the first successful build.
    var antialiasing: Antialiasing?
    var resetHistory = true
    var jitterIndex = 0
    var previousMotionViewProj: float4x4?
    var previousModels: [UInt64: float4x4] = [:]
    var previousEye: SIMD3<Float>?
    var previousForward: SIMD3<Float>?
    var lastLensTime: Double?
    let lens = CameraLens.Targets()
    let nebula = NebulaFroxels.History()
}

private struct ExposurePass {
    var buffer: MTLTexture
    var particles: ParticlePool
    var index: Int
    var isLast: Bool
}

/// GPU time of recent frames, written from Metal's completion thread.
public final class GPUTimer: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [Double] = []

    func record(_ ms: Double) {
        lock.lock(); defer { lock.unlock() }
        samples.append(ms)
    }

    /// Returns and clears the samples gathered so far.
    public func drain() -> [Double] {
        lock.lock(); defer { lock.unlock() }
        defer { samples.removeAll() }
        return samples
    }
}

/// Tunable post-processing settings.
public struct PostSettings: Sendable {
    public var exposure: Float = 1.0
    /// The fraction of the scene's light spread into bloom (no threshold: everything scatters a little).
    public var bloomStrength: Float = 0.05
    public var vignette: Float = 0.18
    /// Lens character (#152), each 0 (off) to 1 (full), then scaled by `lensScale`.
    public var starSpikes: Float = 1
    public var anamorphic: Float = 0.7
    public var halation: Float = 0.6
    public var chromaticFringe: Float = 0.6
    public var grain: Float = 0.6
    /// Applies to all the lens effects: subtle while playing, stronger in photo mode, 0 turns them off.
    public var lensScale: Float = 0.5
    /// The per-map colour grade.
    public var gradeEnabled = true

    public init() {}
}

/// Mirrors `PostParams` in Main.metal.
private struct PostParams {
    var texel: SIMD4<Float>      // xy = source texel size
    var settings: SIMD4<Float>   // x = exposure, y = bloom strength, z = vignette, w = time
    var output = SIMD4<Float>(1, 1, 0, 0)  // x = peak output (1 = SDR), y = dither
    var lens = SIMD4<Float>.zero          // x = star spikes, y = anamorphic, z = halation, w = grain
    var lens2 = SIMD4<Float>.zero         // x = chromatic fringe, y = aspect (width / height)
    var star = SIMD4<Float>.zero          // xy = star's screen UV, z = 1 if in front of the camera, w = spike length
    var starColor = SIMD4<Float>.zero     // rgb = star colour × intensity
    var gradeShadow = SIMD4<Float>(1, 1, 1, 1)     // rgb = shadow tint, w = saturation
    var gradeHighlight = SIMD4<Float>(1, 1, 1, 0)  // rgb = highlight tint, w = warmth
}

private struct ShipBatch {
    var mesh: Int32
    var start: Int
    var count: Int
    var shadowCount: Int
}

private struct ViewFrustum {
    var view: float4x4
    var halfWidth: Float
    var halfHeight: Float

    func intersectsSphere(_ center: SIMD3<Float>, radius: Float) -> Bool {
        let p = view * SIMD4(center, 1)
        let depth = -p.z
        return depth + radius >= 2 && depth - radius <= 20_000
            && abs(p.x) <= depth * halfWidth + radius * sqrt(1 + halfWidth * halfWidth)
            && abs(p.y) <= depth * halfHeight + radius * sqrt(1 + halfHeight * halfHeight)
    }
}

/// Frame flow: scene → 4× MSAA RGBA16F, resolved to an HDR texture → bloom (prefilter, down
/// chain, additive tent upsample) → composite (exposure, bloom, PBR Neutral tonemap, vignette,
/// dither) into the drawable → screen-space HUD on top.
@MainActor
public final class Renderer {
    public static let maxFramesInFlight = 3
    public static let sampleCount = 4
    /// The anti-aliasing the pipelines and targets are built for. Change it with `setAntialiasing`, which commits a
    /// new mode only once every pipeline for it is built; target allocation failures drop it to a cheaper mode.
    public private(set) var antialiasing = Antialiasing(temporal: false, samples: 1)
    /// Raster samples for the scene (1 = off or temporal, 2, 4).
    public var sampleCount: Int { antialiasing.samples }
    /// The scene renders at this fraction of the window's resolution (0.5–1) and is scaled up: by MetalFX with
    /// temporal upscaling, otherwise bilinearly in the composite.
    public var renderScale: Float = 1 {
        didSet { if renderScale != oldValue { invalidateTargets() } }
    }
    /// Whether the scene uses MetalFX temporal anti-aliasing and upscaling: it renders without MSAA at
    /// `renderScale`, jittered, with motion vectors, and MetalFX rebuilds a full-resolution image from several frames.
    public var usesTemporalUpscaling: Bool { antialiasing.temporal }
    public var supportsFrameInterpolation: Bool {
        usesTemporalUpscaling && framePresenter != nil && !frameInterpolationFailed
    }
    private let framePresenter: FramePresenter?
    private var frameInterpolation: FrameInterpolation?
    private var frameInterpolationFailed = false
    private weak var interpolationLayer: CAMetalLayer?
    private var displayCopyPipelines: [MTLPixelFormat: MTLRenderPipelineState] = [:]
    /// Called once for each kind of failure the renderer recovered from (a refused anti-aliasing mode, a render
    /// target, buffer or pipeline it couldn't create), with a line for the player. Failures are also logged.
    public var onFailure: ((String) -> Void)?
    private var reportedFailures: Set<String> = []
    /// Test hooks: fail pipeline builds, the textures whose labels match, or buffer allocations, as if the device
    /// had refused them.
    var failPipelines = false
    var failTextures: (String) -> Bool = { _ in false }
    var failBuffers = false
    /// Jittered renders accumulated per exported photo with temporal upscaling.
    static let photoAccumulation = 12
    static let apertureRatio: Float = 0.018
    /// Length of the Halton jitter sequence before it repeats.
    nonisolated static let jitterPhases = 32
    public static let hdrFormat: MTLPixelFormat = .rgba16Float
    public static let colorFormat: MTLPixelFormat = .bgra8Unorm_srgb
    /// The drawable format for extended dynamic range: linear extended sRGB, 1.0 = the system's SDR (paper) white.
    public static let edrFormat: MTLPixelFormat = .rgba16Float
    /// How far above SDR white the display can go right now (`NSScreen.maximumExtendedDynamicRangeColorComponentValue`);
    /// the tone map stretches its shoulder up to this on EDR drawables. 1 on SDR displays.
    public var displayHeadroom: Float = 1
    /// Until #145 the composite lerped 12% of the way toward a thresholded (mostly black) bloom, which darkened every
    /// mid-tone by 12%. Bloom now conserves energy; this keeps the tone everything was tuned under.
    static let exposureCalibration: Float = 0.88
    public static let depthFormat: MTLPixelFormat = .depth32Float
    static let motionFormat: MTLPixelFormat = .rg16Float
    static let reactiveFormat: MTLPixelFormat = .r8Unorm
    static let linearDepthFormat: MTLPixelFormat = .r32Float
    static let bloomLevels = 6
    private static let shadowSize = 2048
    /// Lights per frame, combat effects first (most influential first), then authored hull lights (nearest first).
    /// Each fragment only shades its cluster's lights (#158), so this is a memory bound, not a shading cost.
    static let lightLimit = 2048   // also the shader's per-tile list size
    private static let beltHazeLimit = 4
    /// Nearest first. Each volume a pixel's ray misses costs only a box test.
    private static let hazardLimit = 24
    private static let hazeLightLimit = 2

    public let device: MTLDevice
    public let meshes: MeshLibrary
    public var post = PostSettings()
    public var cameraBlurEnabled = true
    public var sunShadows = true
    public var modelLightsEnabled = true
    public var beltHazeEnabled = true
    public var nebulaFroxelsEnabled = false
    /// Fade particles against the hulls and rock behind them (#156).
    public var softParticles = true
    /// Every visible light, binned into clusters (#158). Off restores the old limits for comparison: the four most
    /// influential combat lights and eight lights in all.
    public var clusteredLights = true
    /// Point lights in the last frame (diagnostics).
    public private(set) var lastLightCount = 0
    /// The most lights touching any one cluster, in the last frame the GPU finished (diagnostics). Above
    /// `LightClusters.maxLightsPerCluster`, that cluster dropped its least influential lights.
    public var busiestCluster: Int { Int(clusterStats.contents().load(as: UInt32.self)) }
    private let clusterStats: MTLBuffer
    public let gpuTimer = GPUTimer()
    private let queue: MTLCommandQueue
    private let inFlight = DispatchSemaphore(value: Renderer.maxFramesInFlight)
    private var frameIndex = 0
    private var slots: [FrameBuffers]

    /// The compiled Main.metal, kept so an anti-aliasing change rebuilds pipelines without recompiling.
    private var library: MTLLibrary?
    private var backdropPipeline: MTLRenderPipelineState!
    private var shipPipeline: MTLRenderPipelineState!
    private var sunShadowPipeline: MTLRenderPipelineState!
    private var clusterPipeline: MTLComputePipelineState!
    private var decalPipeline: MTLRenderPipelineState!
    private var shieldPipeline: MTLRenderPipelineState!
    private var beamPipeline: MTLRenderPipelineState!
    private var spritePipeline: MTLRenderPipelineState!
    private var hudPipeline: MTLRenderPipelineState!
    private var hudEDRPipeline: MTLRenderPipelineState!
    private var compositeEDRPipeline: MTLRenderPipelineState!
    /// SDR copy of the final image for screenshots when the drawable is EDR (PNGs stay 8-bit sRGB).
    private var sdrCapture: MTLTexture?
    private var bloomPrefilterPipeline: MTLRenderPipelineState!
    private var bloomDownPipeline: MTLRenderPipelineState!
    private var bloomUpPipeline: MTLRenderPipelineState!
    private var compositePipeline: MTLRenderPipelineState!
    private var fogPipeline: MTLRenderPipelineState!
    private var fogTexture: MTLTexture?
    private let sky: SkyLighting
    private let nebulaFroxels: NebulaFroxels
    private let particlePool: ParticlePool
    private let cameraLens: CameraLens
    private var photoParticles: ParticlePool?
    /// GPU particles alive as of the last finished frame (diagnostics).
    public var liveParticles: Int { particlePool.liveCount }
    private let depthWrite: MTLDepthStencilState
    private let depthTestOnly: MTLDepthStencilState
    private let depthOff: MTLDepthStencilState
    private let linearClamp: MTLSamplerState
    private let shieldMesh: Int32
    private let whiteTexture: MTLTexture
    private let sunShadowMap: MTLTexture

    private let temporalSupported: Bool
    /// The window's targets and temporal history, and a separate set for photo and clip exports, so an export
    /// rendered between live frames neither resizes the live targets nor disturbs their history.
    private let liveTargets = RenderTargets()
    private let captureTargets = RenderTargets()
    private var targets: RenderTargets


    public init(device: MTLDevice) throws {
        self.device = device
        self.queue = device.makeCommandQueue()!
        temporalSupported = MTLFXTemporalScalerDescriptor.supportsDevice(device)
        framePresenter = MTLFXFrameInterpolatorDescriptor.supportsDevice(device) ? FramePresenter(device: device) : nil
        targets = liveTargets
        self.meshes = MeshLibrary(device: device)
        self.shieldMesh = meshes.id(for: "internal:shield")

        func depthState(write: Bool, test: Bool) -> MTLDepthStencilState {
            let d = MTLDepthStencilDescriptor()
            d.depthCompareFunction = test ? .less : .always
            d.isDepthWriteEnabled = write
            return device.makeDepthStencilState(descriptor: d)!
        }
        depthWrite = depthState(write: true, test: true)
        depthTestOnly = depthState(write: false, test: true)
        depthOff = depthState(write: false, test: false)

        let sampler = MTLSamplerDescriptor()
        sampler.minFilter = .linear
        sampler.magFilter = .linear
        sampler.mipFilter = .linear
        sampler.sAddressMode = .clampToEdge
        sampler.tAddressMode = .clampToEdge
        linearClamp = device.makeSamplerState(descriptor: sampler)!

        let white = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false)
        whiteTexture = device.makeTexture(descriptor: white)!
        var pixel: UInt32 = 0xFFFF_FFFF
        whiteTexture.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &pixel, bytesPerRow: 4)

        let shadow = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: Renderer.depthFormat,
            width: Self.shadowSize, height: Self.shadowSize, mipmapped: false)
        shadow.storageMode = .private
        shadow.usage = [.renderTarget, .shaderRead]
        guard let sunShadowMap = device.makeTexture(descriptor: shadow) else {
            throw RendererError.pipeline("Could not allocate the sun shadow map")
        }
        sunShadowMap.label = "Sun shadow depth"
        self.sunShadowMap = sunShadowMap
        sky = try SkyLighting(device: device)
        nebulaFroxels = try NebulaFroxels(device: device)
        particlePool = try ParticlePool(device: device)
        cameraLens = CameraLens(device: device)
        clusterStats = device.makeBuffer(length: 16, options: .storageModeShared)!

        slots = (0..<Renderer.maxFramesInFlight).map { _ in
            FrameBuffers(uniforms: device.makeBuffer(length: MemoryLayout<FrameUniforms>.stride,
                                                     options: .storageModeShared)!)
        }
        let library = try Self.makeShaderLibrary(device: device)
        self.library = library
        // MetalFX where supported, else 4× MSAA where supported, else off.
        var mode: Antialiasing? = Antialiasing(temporal: true, samples: 1)
        while let candidate = mode {
            if let set = try? pipelines(library: library, for: resolve(candidate)) {
                commit(set)
                break
            }
            mode = candidate.cheaper
        }
        if mode == nil { commit(try pipelines(library: library, for: Antialiasing(temporal: false, samples: 1))) }
    }

    /// Switches anti-aliasing (MetalFX temporal, or MSAA at 1, 2 or 4 samples; temporal falls back to MSAA where
    /// MetalFX isn't supported). Builds the full pipeline set for the new mode first and commits nothing if that
    /// fails: the previous mode stays and the error is thrown (and reported once). Targets rebuild on the next frame.
    public func setAntialiasing(temporalUpscaling: Bool, sampleCount: Int) throws {
        do {
            let mode = try resolve(Antialiasing(temporal: temporalUpscaling, samples: sampleCount))
            guard mode != antialiasing else { return }
            try apply(mode)
        } catch {
            report("antialiasing", "Anti-aliasing unchanged: \(error)")
            throw error
        }
    }

    /// The mode this device can render for a request: MSAA where MetalFX isn't supported; a supported count.
    private func resolve(_ requested: Antialiasing) throws -> Antialiasing {
        if requested.temporal {
            if temporalSupported { return requested }
            return try resolve(Antialiasing(temporal: false, samples: Renderer.sampleCount))
        }
        guard [1, 2, 4].contains(requested.samples) else {
            throw RendererError.unsupported("\(requested.samples)× MSAA (use 1, 2 or 4)")
        }
        guard device.supportsTextureSampleCount(requested.samples) else {
            throw RendererError.unsupported("\(requested.samples)× MSAA on \(device.name)")
        }
        return requested
    }

    /// Builds every pipeline for `mode`, then switches to it.
    private func apply(_ mode: Antialiasing) throws {
        guard let library else { throw RendererError.noShaderSource }
        commit(try pipelines(library: library, for: mode))
        invalidateTargets()
    }

    private func report(_ key: String, _ message: String) {
        NSLog("Renderer: \(message)")
        guard reportedFailures.insert(key).inserted else { return }
        onFailure?(message)
    }

    /// Compiles Main.metal from the bundle.
    nonisolated static func makeShaderLibrary(device: MTLDevice) throws -> MTLLibrary {
        guard let url = Bundle.module.url(forResource: "Main", withExtension: "metal", subdirectory: "Shaders") else {
            throw RendererError.noShaderSource
        }
        let source = try String(contentsOf: url, encoding: .utf8)
        let options = MTLCompileOptions()
        options.mathMode = .fast
        return try device.makeLibrary(source: source, options: options)
    }

    /// Recompile shaders from source. Safe to call while running (hot reload); on failure the
    /// previous pipelines stay active and the error is thrown for display.
    public func reloadShaders() throws {
        let library = try Self.makeShaderLibrary(device: device)
        let set = try pipelines(library: library, for: antialiasing)
        self.library = library
        displayCopyPipelines.removeAll()
        frameInterpolationFailed = false
        resetFrameInterpolation()
        commit(set)
    }

    /// Every pipeline the renderer draws with, built for one anti-aliasing mode. Built whole before any replaces the
    /// live set, so a failure leaves a complete, consistent set in place.
    private struct PipelineSet {
        var antialiasing: Antialiasing
        var backdrop, ship, sunShadow, decal, shield, beam, sprite, hud, hudEDR, compositeEDR: MTLRenderPipelineState
        var bloomPrefilter, bloomDown, bloomUp, composite, fog: MTLRenderPipelineState
        var cluster: MTLComputePipelineState
        var particles: ParticlePool.Pipelines
        var sky: SkyLighting.Pipelines
        var nebula: NebulaFroxels.Pipelines
        var lens: CameraLens.Pipelines
    }

    private func commit(_ set: PipelineSet) {
        antialiasing = set.antialiasing
        backdropPipeline = set.backdrop
        shipPipeline = set.ship
        sunShadowPipeline = set.sunShadow
        clusterPipeline = set.cluster
        decalPipeline = set.decal
        shieldPipeline = set.shield
        beamPipeline = set.beam
        spritePipeline = set.sprite
        hudPipeline = set.hud
        hudEDRPipeline = set.hudEDR
        compositeEDRPipeline = set.compositeEDR
        bloomPrefilterPipeline = set.bloomPrefilter
        bloomDownPipeline = set.bloomDown
        bloomUpPipeline = set.bloomUp
        compositePipeline = set.composite
        fogPipeline = set.fog
        particlePool.pipelines = set.particles
        photoParticles?.pipelines = set.particles
        cameraLens.use(set.lens)
        sky.pipelines = set.sky
        nebulaFroxels.use(set.nebula)
        liveTargets.nebula.invalidate()
        captureTargets.nebula.invalidate()
    }

    private func pipelines(library: MTLLibrary, for mode: Antialiasing) throws -> PipelineSet {
        if failPipelines { throw RendererError.pipeline("injected failure") }
        enum Blend { case none, premultiplied, additive }
        func pipeline(_ vertex: String, _ fragment: String, blend: Blend, format: MTLPixelFormat = Renderer.hdrFormat,
                      samples: Int? = nil, depth: Bool = true) throws -> MTLRenderPipelineState {
            let d = MTLRenderPipelineDescriptor()
            d.label = fragment
            d.vertexFunction = library.makeFunction(name: vertex)
            d.fragmentFunction = library.makeFunction(name: fragment)
            d.rasterSampleCount = samples ?? mode.samples
            d.depthAttachmentPixelFormat = depth ? Renderer.depthFormat : .invalid
            let c = d.colorAttachments[0]!
            c.pixelFormat = format
            if depth {
                // Scene pass: motion vectors and the reactive mask for MetalFX. Opaque passes write both; blended
                // effects leave motion alone and raise the reactive mask (max).
                let motion = d.colorAttachments[1]!, reactive = d.colorAttachments[2]!
                let linearDepth = d.colorAttachments[3]!
                motion.pixelFormat = Renderer.motionFormat
                reactive.pixelFormat = Renderer.reactiveFormat
                linearDepth.pixelFormat = Renderer.linearDepthFormat
                if blend != .none {
                    motion.writeMask = []
                    linearDepth.writeMask = []
                    reactive.isBlendingEnabled = true
                    reactive.rgbBlendOperation = .max
                    reactive.alphaBlendOperation = .max
                    reactive.sourceRGBBlendFactor = .one
                    reactive.destinationRGBBlendFactor = .one
                    reactive.sourceAlphaBlendFactor = .one
                    reactive.destinationAlphaBlendFactor = .one
                }
            }
            switch blend {
            case .none:
                break
            case .premultiplied:
                // Shaders output alpha 0 for purely additive light.
                c.isBlendingEnabled = true
                c.sourceRGBBlendFactor = .one
                c.sourceAlphaBlendFactor = .one
                c.destinationRGBBlendFactor = .oneMinusSourceAlpha
                c.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            case .additive:
                c.isBlendingEnabled = true
                c.sourceRGBBlendFactor = .one
                c.sourceAlphaBlendFactor = .one
                c.destinationRGBBlendFactor = .one
                c.destinationAlphaBlendFactor = .one
            }
            do {
                return try device.makeRenderPipelineState(descriptor: d)
            } catch {
                throw RendererError.pipeline("\(vertex)/\(fragment): \(error)")
            }
        }
        let backdrop = try pipeline("backdrop_vertex", "backdrop_fragment", blend: .none)
        let ship = try pipeline("ship_vertex", "ship_fragment", blend: .none)
        let shadowDescriptor = MTLRenderPipelineDescriptor()
        shadowDescriptor.label = "Sun shadow caster"
        shadowDescriptor.vertexFunction = library.makeFunction(name: "sun_shadow_vertex")
        shadowDescriptor.depthAttachmentPixelFormat = Renderer.depthFormat
        let sunShadow = try device.makeRenderPipelineState(descriptor: shadowDescriptor)
        guard let clusterFunction = library.makeFunction(name: "cluster_lights") else {
            throw RendererError.pipeline("Missing cluster_lights")
        }
        let clusterLights = try device.makeComputePipelineState(function: clusterFunction)
        let decal = try pipeline("decal_vertex", "decal_fragment", blend: .premultiplied)
        let shield = try pipeline("shield_vertex", "shield_fragment", blend: .premultiplied)
        let beam = try pipeline("beam_vertex", "beam_fragment", blend: .premultiplied)
        let sprite = try pipeline("sprite_vertex", "sprite_fragment", blend: .premultiplied)
        let hud = try pipeline("hud_sprite_vertex", "hud_sprite_fragment", blend: .premultiplied,
                               format: Renderer.colorFormat, samples: 1, depth: false)
        let prefilter = try pipeline("fullscreen_vertex", "bloom_prefilter", blend: .none, samples: 1, depth: false)
        let down = try pipeline("fullscreen_vertex", "bloom_down", blend: .none, samples: 1, depth: false)
        let up = try pipeline("fullscreen_vertex", "bloom_up", blend: .additive, samples: 1, depth: false)
        let fog = try pipeline("fog_vertex", "fog_fragment", blend: .premultiplied)
        let composite = try pipeline("fullscreen_vertex", "composite_fragment", blend: .none,
                                     format: Renderer.colorFormat, samples: 1, depth: false)
        let bake = { (fragment: String, format: MTLPixelFormat) in
            try pipeline("fullscreen_vertex", fragment, blend: .none, format: format, samples: 1, depth: false)
        }
        return PipelineSet(
            antialiasing: mode, backdrop: backdrop, ship: ship, sunShadow: sunShadow, decal: decal, shield: shield,
            beam: beam, sprite: sprite, hud: hud,
            hudEDR: try pipeline("hud_sprite_vertex", "hud_sprite_fragment", blend: .premultiplied,
                                 format: Renderer.edrFormat, samples: 1, depth: false),
            compositeEDR: try pipeline("fullscreen_vertex", "composite_fragment", blend: .none,
                                       format: Renderer.edrFormat, samples: 1, depth: false),
            bloomPrefilter: prefilter, bloomDown: down, bloomUp: up, composite: composite, fog: fog,
            cluster: clusterLights,
            particles: try ParticlePool.makePipelines(
                device: device, library: library,
                draw: try pipeline("particle_vertex", "particle_fragment", blend: .premultiplied)),
            sky: try SkyLighting.Pipelines(
                gas: bake("sky_gas_fragment", .rgba16Float), environment: bake("sky_environment_fragment", .rgba16Float),
                prefilter: bake("sky_prefilter_fragment", .rgba16Float),
                irradiance: bake("sky_irradiance_fragment", .rgba16Float),
                brdf: bake("brdf_lut_fragment", .rg16Float),
                transmittance: bake("atmosphere_transmittance_fragment", .rgba16Float),
                multipleScattering: bake("atmosphere_multiple_scattering_fragment", .rgba16Float)),
            nebula: try NebulaFroxels.makePipelines(device: device, library: library),
            lens: try CameraLens.makePipelines(device: device, library: library,
                bokeh: bake("lens_bokeh_fragment", Renderer.hdrFormat),
                resolve: bake("lens_resolve_fragment", Renderer.hdrFormat),
                filterShutter: bake("lens_shutter_filter_fragment", Renderer.hdrFormat)))
    }

    private func invalidateTargets() {
        liveTargets.targetSize = .zero
        captureTargets.targetSize = .zero
        frameInterpolationFailed = false
        frameInterpolation = nil
        resetFrameInterpolation()
    }

    /// Drop queued presents and start the next pair with a freshly rendered frame.
    public func resetFrameInterpolation() {
        if interpolationLayer != nil { framePresenter?.discardPendingFrames() }
        interpolationLayer = nil
        frameInterpolation?.reset = true
    }

    public func drainFramePresentationSamples() -> [(time: Double, generated: Bool)] {
        framePresenter?.drainSamples() ?? []
    }

    private func displayCopyPipeline(format: MTLPixelFormat) -> MTLRenderPipelineState? {
        if let pipeline = displayCopyPipelines[format] { return pipeline }
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.label = "Copy display frame"
        descriptor.vertexFunction = library?.makeFunction(name: "fullscreen_vertex")
        descriptor.fragmentFunction = library?.makeFunction(name: "display_copy_fragment")
        descriptor.colorAttachments[0].pixelFormat = format
        guard descriptor.vertexFunction != nil, descriptor.fragmentFunction != nil,
              let pipeline = try? device.makeRenderPipelineState(descriptor: descriptor) else { return nil }
        displayCopyPipelines[format] = pipeline
        return pipeline
    }

    /// (Re)creates the offscreen targets when the render or output size or the anti-aliasing changes. The new set is
    /// built whole before it replaces the old one. When the device refuses it, anti-aliasing drops to the next cheaper
    /// mode (reported once) and the build retries; false if even no anti-aliasing can be allocated, and the caller
    /// skips the frame.
    private func ensureTargets(render: SIMD2<Int>, output: SIMD2<Int>, shutter: Bool) -> Bool {
        while true {
            // The shutter supplies its own jitter and resolves in HDR. The raster sample count stays
            // compatible with the active pipelines, but MetalFX must not blend different shutter times.
            let mode = shutter ? Antialiasing(temporal: false, samples: antialiasing.samples) : antialiasing
            let hdrSize = mode.temporal ? output : render
            if targets.targetSize == render, targets.outputTargetSize == hdrSize, targets.antialiasing == mode {
                return true
            }
            do {
                try buildTargets(render: render, output: output, mode: mode)
                return true
            } catch {
                if shutter {
                    report("shutter-targets", "Skipping shutter exposure: \(error)")
                    return false
                }
                guard let cheaper = mode.cheaper else {
                    report("targets-skipped", "Skipping frames: \(error) at \(render.x)×\(render.y)")
                    return false
                }
                report("targets-reduced", "Reduced anti-aliasing: \(error) at \(render.x)×\(render.y)")
                do {
                    try apply(cheaper)
                } catch {
                    report("targets-pipelines", "Skipping frames: \(error)")
                    return false
                }
            }
        }
    }

    private func buildTargets(render: SIMD2<Int>, output: SIMD2<Int>, mode: Antialiasing) throws {
        let samples = mode.samples
        let hdrSize = mode.temporal ? output : render

        func texture(_ label: String, _ format: MTLPixelFormat, _ size: SIMD2<Int>, usage: MTLTextureUsage,
                     memoryless: Bool = false, multisample: Bool = false) throws -> MTLTexture {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: size.x, height: size.y,
                                                             mipmapped: false)
            if multisample {
                d.textureType = .type2DMultisample
                d.sampleCount = samples
            }
            d.usage = usage
            d.storageMode = memoryless ? .memoryless : .private
            guard !failTextures(label), let t = device.makeTexture(descriptor: d) else {
                throw RendererError.allocation("the \(label) target")
            }
            t.label = label
            return t
        }

        var scaler: MTLFXTemporalScaler?
        if mode.temporal {
            let d = MTLFXTemporalScalerDescriptor()
            d.inputWidth = render.x
            d.inputHeight = render.y
            d.outputWidth = output.x
            d.outputHeight = output.y
            d.colorTextureFormat = Renderer.hdrFormat
            d.depthTextureFormat = Renderer.depthFormat
            d.motionTextureFormat = Renderer.motionFormat
            d.outputTextureFormat = Renderer.hdrFormat
            d.isAutoExposureEnabled = true
            d.isReactiveMaskTextureEnabled = true
            d.reactiveMaskTextureFormat = Renderer.reactiveFormat
            guard let made = d.makeTemporalScaler(device: device) else {
                throw RendererError.allocation("the MetalFX temporal scaler")
            }
            scaler = made
        }
        let msaaColor: MTLTexture?, sceneColor: MTLTexture?, sceneDepth: MTLTexture?
        let depth: MTLTexture, motion: MTLTexture, reactive: MTLTexture, hdr: MTLTexture
        let msaaMotion: MTLTexture?
        if let scaler {
            msaaColor = nil
            sceneColor = try texture("Scene color", Renderer.hdrFormat, render,
                                     usage: [.renderTarget, .shaderRead, scaler.colorTextureUsage])
            sceneDepth = try texture("Scene depth", Renderer.depthFormat, render,
                                     usage: [.renderTarget, .shaderRead, scaler.depthTextureUsage])
            depth = sceneDepth!
            motion = try texture("Motion", Renderer.motionFormat, render,
                                 usage: [.renderTarget, .shaderRead, scaler.motionTextureUsage])
            msaaMotion = nil
            reactive = try texture("Reactive", Renderer.reactiveFormat, render,
                                   usage: [.renderTarget, scaler.reactiveMaskTextureUsage])
            hdr = try texture("HDR", Renderer.hdrFormat, output, usage: [.renderTarget, .shaderRead, scaler.outputTextureUsage])
        } else {
            // Resolve motion for the cinematic shutter even when MetalFX is off.
            let multisample = samples > 1
            sceneColor = nil
            sceneDepth = nil
            msaaColor = multisample ? try texture("MSAA color", Renderer.hdrFormat, render, usage: .renderTarget,
                                                  memoryless: true, multisample: true) : nil
            depth = try texture("Depth", Renderer.depthFormat, render, usage: .renderTarget, memoryless: true,
                                multisample: multisample)
            motion = try texture("Motion", Renderer.motionFormat, render, usage: [.renderTarget, .shaderRead])
            msaaMotion = multisample
                ? try texture("MSAA motion", Renderer.motionFormat, render, usage: .renderTarget,
                              memoryless: true, multisample: true)
                : nil
            reactive = try texture("Reactive (unused)", Renderer.reactiveFormat, render, usage: .renderTarget,
                                   memoryless: true, multisample: multisample)
            hdr = try texture("HDR", Renderer.hdrFormat, render, usage: [.renderTarget, .shaderRead])
        }
        let linearDepth = try texture("Scene distance", Renderer.linearDepthFormat, render, usage: [.renderTarget, .shaderRead])
        let msaaLinearDepth = samples > 1 && !mode.temporal
            ? try texture("MSAA scene distance", Renderer.linearDepthFormat, render, usage: .renderTarget,
                          memoryless: true, multisample: true)
            : nil
        var bloomMips: [MTLTexture] = []
        var w = max(hdrSize.x / 2, 1), h = max(hdrSize.y / 2, 1)
        for i in 0..<Renderer.bloomLevels {
            bloomMips.append(try texture("Bloom \(i)", Renderer.hdrFormat, SIMD2(w, h), usage: [.renderTarget, .shaderRead]))
            w = max(w / 2, 1)
            h = max(h / 2, 1)
        }

        // Everything allocated: switch over.
        targets.targetSize = render
        targets.outputTargetSize = hdrSize
        targets.antialiasing = mode
        targets.resetHistory = true
        targets.nebula.invalidate()
        targets.temporalScaler = scaler
        targets.msaaColor = msaaColor
        targets.sceneColor = sceneColor
        targets.sceneDepth = sceneDepth
        targets.msaaDepth = depth
        targets.motionTarget = motion
        targets.msaaMotion = msaaMotion
        targets.lastLensTime = nil
        targets.reactiveTarget = reactive
        targets.hdr = hdr
        targets.linearDepth = linearDepth
        targets.msaaLinearDepth = msaaLinearDepth
        targets.bloomMips = bloomMips
    }

    /// Low-discrepancy sub-pixel offsets in (-0.5, 0.5), one per frame.
    nonisolated static func halton(_ index: Int, base: Int) -> Float {
        var f: Float = 1, r: Float = 0, i = index
        while i > 0 {
            f /= Float(base)
            r += f * Float(i % base)
            i /= base
        }
        return r
    }

    /// Grow-only per-frame buffer; nil for no items. Throws if it must grow and can't, keeping the old buffer.
    private func upload<T>(_ items: [T], into slot: inout MTLBuffer?, _ label: String) throws -> MTLBuffer? {
        guard !items.isEmpty else { return nil }
        let needed = MemoryLayout<T>.stride * items.count
        if (slot?.length ?? 0) < needed {
            guard !failBuffers, let grown = device.makeBuffer(length: max(needed * 2, 4096), options: .storageModeShared) else {
                throw RendererError.allocation("\(needed / 1024) KB for \(label)")
            }
            grown.label = label
            slot = grown
        }
        guard let buffer = slot else { return nil }
        items.withUnsafeBytes { buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: needed) }
        return buffer
    }

    private func encodeSunShadow(_ commands: MTLCommandBuffer, uniforms: MTLBuffer,
                                 ships: MTLBuffer, batches: [ShipBatch]) -> Bool {
        let pass = MTLRenderPassDescriptor()
        pass.depthAttachment.texture = sunShadowMap
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = 1
        pass.depthAttachment.storeAction = .store
        guard let encoder = commands.makeRenderCommandEncoder(descriptor: pass) else { return false }
        encoder.label = "Sun shadows"
        encoder.setRenderPipelineState(sunShadowPipeline)
        encoder.setDepthStencilState(depthWrite)
        encoder.setVertexBuffer(ships, offset: 0, index: 1)
        encoder.setVertexBuffer(uniforms, offset: 0, index: 2)
        for batch in batches where batch.shadowCount > 0 {
            let gpu = meshes.meshes[Int(batch.mesh)]
            encoder.setVertexBuffer(gpu.vertexBuffer, offset: 0, index: 0)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: gpu.vertexCount,
                                   instanceCount: batch.shadowCount, baseInstance: batch.start)
        }
        encoder.endEncoding()
        return true
    }

    private func visiblePointLights(ships: [ShipDraw], batches: [ShipBatch], combat: [ModelPointLight],
                                    frustum: ViewFrustum, eye: SIMD3<Float>) -> (lights: [ModelPointLight], combatCount: Int) {
        let effects = combat.compactMap { light -> (light: ModelPointLight, influence: Float)? in
            guard frustum.intersectsSphere(light.position, radius: light.range) else { return nil }
            // Compare energy over apparent area, with a floor for cameras inside a light.
            let distanceSquared = max(length_squared(light.position - eye), light.range * light.range)
            return (light, light.colorAndIntensity.w / distanceSquared)
        }
        let combatLights = effects.sorted { $0.influence > $1.influence }
            .prefix(clusteredLights ? Self.lightLimit : 4).map(\.light)
        guard modelLightsEnabled else { return (combatLights, combatLights.count) }
        var candidates: [(light: ModelPointLight, distance: Float)] = []
        for batch in batches {
            let authored = meshes.meshes[Int(batch.mesh)].pointLights
            guard !authored.isEmpty else { continue }
            for ship in ships[batch.start..<(batch.start + batch.count)] where ship.emitsModelLights {
                for localLight in authored {
                    let light = localLight.transformed(by: ship.instance.model)
                    let radius = light.range
                    guard radius > 0, frustum.intersectsSphere(light.position, radius: radius) else { continue }
                    candidates.append((light, max(0, length(light.position - eye) - radius)))
                }
            }
        }
        let authoredLights = candidates.sorted { $0.distance < $1.distance }
            .prefix((clusteredLights ? Self.lightLimit : 8) - combatLights.count).map(\.light)
        return (combatLights + authoredLights, combatLights.count)
    }

    /// Lists the lights touching each cluster of the view (#158). Cluster buffers follow the render size.
    /// Grows the cluster buffers to the view's cluster count; throws, keeping the old ones, if they can't grow.
    private func ensureClusterBuffers(_ clusters: LightClusters) throws {
        let count = clusters.clusterCount
        guard (targets.clusterCounts?.length ?? 0) < count * MemoryLayout<UInt32>.stride
                || targets.clusterLights == nil else { return }
        guard !failBuffers,
              let counts = device.makeBuffer(length: count * MemoryLayout<UInt32>.stride, options: .storageModePrivate),
              let lists = device.makeBuffer(length: count * LightClusters.maxLightsPerCluster * MemoryLayout<UInt16>.stride,
                                            options: .storageModePrivate) else {
            throw RendererError.allocation("light cluster lists for \(count) clusters")
        }
        counts.label = "Light cluster counts"
        lists.label = "Light cluster lists"
        targets.clusterCounts = counts
        targets.clusterLights = lists
    }

    private func encodeLightClusters(_ commands: MTLCommandBuffer, _ clusters: inout LightClusters, lights: MTLBuffer?) {
        guard let lights else { return }
        // The busiest-cluster stat starts each frame at zero, cleared in order with the frames before it.
        if let blit = commands.makeBlitCommandEncoder() {
            blit.fill(buffer: clusterStats, range: 0..<4, value: 0)
            blit.endEncoding()
        }
        guard let counts = targets.clusterCounts, let indices = targets.clusterLights else { return }
        clusters.encode(commands, pipeline: clusterPipeline, viewLights: lights, counts: counts, indices: indices,
                        busiest: clusterStats)
    }

    private func visibleBeltHaze(_ frame: FrameData, frustum: ViewFrustum) -> [BeltHazeVolume] {
        guard beltHazeEnabled else { return [] }
        let eye = frame.camera.eye
        let zoom = min(1, max(0, (frame.camera.distance - 180) / 520))
        let densityScale = 1 - 0.72 * zoom * zoom * (3 - 2 * zoom)
        return frame.beltHaze.filter { frustum.intersectsSphere($0.center, radius: $0.boundingRadius) }
            .sorted { distance($0.center, eye) - $0.boundingRadius < distance($1.center, eye) - $1.boundingRadius }
            .prefix(Self.beltHazeLimit)
            .map {
                var volume = $0
                volume.centerAndDensity.w *= densityScale
                return volume
            }
    }

    public func draw(_ frame: FrameData, in view: MTKView,
                     interpolateFrames: Bool = false, measurePresentation: Bool = false,
                     photoCapture: (@Sendable (CGImage?) -> Void)? = nil) {
        let layer = interpolateFrames && supportsFrameInterpolation && photoCapture == nil && pendingCapture == nil
            ? view.layer as? CAMetalLayer : nil
        if interpolationLayer !== layer {
            resetFrameInterpolation()
            interpolationLayer = layer
        }
        guard let photoCapture else {
            let interpolatedOutput = layer.map {
                FramePresenter.Output(layer: $0, format: view.colorPixelFormat, measure: measurePresentation)
            }
            draw(frame, size: view.drawableSize, scale: max(0.25, min(1, Double(renderScale))), targets: liveTargets,
                 photoCapture: nil, interpolatedOutput: interpolatedOutput) {
                guard let drawable = view.currentDrawable else { return nil }
                return (drawable.texture, drawable)
            }
            return
        }
        capture(frame, size: view.drawableSize, completion: photoCapture) {
            view.currentDrawable.map { ($0.texture, $0) }
        }
    }

    public func capturePhoto(_ frame: FrameData, into texture: MTLTexture,
                             completion: @escaping @Sendable (CGImage?) -> Void) {
        capture(frame, size: CGSize(width: texture.width, height: texture.height), completion: completion) {
            (texture, nil)
        }
    }

    /// Render a shutter exposure from chronological snapshots using different times, lens points and pixel samples.
    /// The scene is averaged in linear HDR, then bloomed and tone-mapped once.
    @MainActor
    public func captureExposure(_ samples: [FrameData], size: CGSize, into destination: MTLTexture? = nil) async -> CGImage? {
        let width = destination?.width ?? Int(size.width)
        let height = destination?.height ?? Int(size.height)
        guard !samples.isEmpty, width > 0, height > 0,
              let buffer = cameraLens.exposureBuffer(width: width, height: height) else { return nil }
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: Self.colorFormat, width: width, height: height,
                                                            mipmapped: false)
        desc.storageMode = .private
        desc.usage = .renderTarget
        guard let output = destination ?? device.makeTexture(descriptor: desc) else { return nil }
        if photoParticles == nil {
            photoParticles = try? ParticlePool(device: device)
            photoParticles?.pipelines = particlePool.pipelines
        }
        guard let photoParticles else { return nil }
        for (index, frame) in samples.enumerated() {
            if Task.isCancelled { return nil }
            let exposure = ExposurePass(buffer: buffer, particles: photoParticles, index: index, isLast: index == samples.count - 1)
            if exposure.isLast {
                return await withCheckedContinuation { continuation in
                    draw(frame, size: CGSize(width: width, height: height), scale: 1, targets: captureTargets,
                         photoCapture: { continuation.resume(returning: $0) }, exposure: exposure) { (output, nil) }
                }
            }
            let finished = await withCheckedContinuation { continuation in
                draw(frame, size: CGSize(width: width, height: height), scale: 1, targets: captureTargets,
                     photoCapture: nil, exposure: exposure,
                     sampleCompleted: { continuation.resume(returning: $0) }) { (output, nil) }
            }
            if !finished { return nil }
        }
        return nil
    }

    /// A photo at full resolution on the capture targets. With temporal upscaling the still frame is rendered
    /// several times with fresh jitter and accumulated: a supersampled image, with no history from other frames.
    private func capture(_ frame: FrameData, size: CGSize, completion: @escaping @Sendable (CGImage?) -> Void,
                         output: () -> (MTLTexture, CAMetalDrawable?)?) {
        if usesTemporalUpscaling {
            captureTargets.resetHistory = true
            captureTargets.previousMotionViewProj = nil
            captureTargets.previousModels = [:]
            for _ in 1..<Self.photoAccumulation {
                draw(frame, size: size, scale: 1, targets: captureTargets, photoCapture: nil) {
                    output().map { ($0.0, nil) }  // present only the last render
                }
            }
        }
        draw(frame, size: size, scale: 1, targets: captureTargets, photoCapture: completion, output: output)
    }

    private func draw(_ frame: FrameData, size outputSize: CGSize, scale: Double, targets: RenderTargets,
                      photoCapture: (@Sendable (CGImage?) -> Void)?,
                      exposure: ExposurePass? = nil, sampleCompleted: (@Sendable (Bool) -> Void)? = nil,
                      interpolatedOutput: FramePresenter.Output? = nil,
                      output: () -> (MTLTexture, CAMetalDrawable?)?) {
        self.targets = targets
        let previousFrameIndex = frameIndex
        var photoEncoded = false
        var submitted = false
        defer {
            if !photoEncoded { photoCapture?(nil) }
            if !submitted {
                frameIndex = previousFrameIndex
                sampleCompleted?(false)
            }
        }
        guard outputSize.width > 0, outputSize.height > 0 else { return }
        inFlight.wait()
        frameIndex = (frameIndex + 1) % Renderer.maxFramesInFlight
        var slot = slots[frameIndex]
        guard ensureTargets(render: SIMD2(max(1, Int(outputSize.width * scale)), max(1, Int(outputSize.height * scale))),
                            output: SIMD2(max(1, Int(outputSize.width)), max(1, Int(outputSize.height))),
                            shutter: exposure != nil) else {
            inFlight.signal()
            return
        }
        var interpolation: FrameInterpolation?
        var presentationFrame: FrameInterpolation.Frame?
        if let interpolatedOutput, supportsFrameInterpolation, let depth = targets.sceneDepth {
            let width = Int(outputSize.width), height = Int(outputSize.height)
            if frameInterpolation?.depth !== depth || frameInterpolation?.width != width
                || frameInterpolation?.height != height {
                framePresenter?.discardPendingFrames()
                frameInterpolation = FrameInterpolation(device: device, depth: depth, motion: targets.motionTarget,
                                                        width: width, height: height, frameCount: Self.maxFramesInFlight)
            }
            if let state = frameInterpolation, displayCopyPipeline(format: interpolatedOutput.format) != nil {
                let frame = state.frames[frameIndex]
                guard frame.available.wait(timeout: .now()) == .success else {
                    inFlight.signal()
                    return
                }
                interpolation = state
                presentationFrame = frame
            } else {
                frameInterpolationFailed = true
                frameInterpolation = nil
                resetFrameInterpolation()
                report("frame-interpolation", "Frame interpolation is unavailable. Using regular presentation.")
            }
        }
        defer {
            if !submitted, let presentationFrame {
                interpolation?.reset = true
                presentationFrame.available.signal()
            }
        }

        let size = SIMD2<Float>(Float(targets.targetSize.x), Float(targets.targetSize.y))
        let aspect = size.x / size.y
        let centeredView = frame.camera.viewMatrix()
        let halfHeight = tan(frame.camera.fovY * 0.5)
        let right = SIMD3(centeredView.columns.0.x, centeredView.columns.1.x, centeredView.columns.2.x)
        let up = SIMD3(centeredView.columns.0.y, centeredView.columns.1.y, centeredView.columns.2.y)
        let forward = -SIMD3(centeredView.columns.0.z, centeredView.columns.1.z, centeredView.columns.2.z)
        var eye = frame.camera.eye
        var viewMatrix = centeredView
        var sensorShift = SIMD3<Float>.zero
        if let exposure {
            let phase = exposure.index + 1
            let angle = 2 * Float.pi * Self.halton(phase, base: 7)
            let focus = max(2, frame.camera.distance)
            let aperture = sqrt(Self.halton(phase, base: 5)) * focus * Self.apertureRatio
            let offset = SIMD2(cos(angle), sin(angle)) * aperture
            let shift = right * offset.x + up * offset.y
            eye += shift
            viewMatrix = centeredView * .translation(-shift)
            sensorShift = SIMD3(offset.x / (focus * halfHeight * aspect), offset.y / (focus * halfHeight), 0)
        }
        let frustum = ViewFrustum(view: viewMatrix, halfWidth: halfHeight * aspect, halfHeight: halfHeight)
        let motionViewProj = float4x4.translation(sensorShift) * frame.camera.projectionMatrix(aspect: aspect) * viewMatrix
        let isCut = targets.previousEye.map { distance($0, eye) > max(25, frame.camera.distance * 0.35) } ?? true
            || (targets.previousForward.map { dot($0, forward) < 0.94 } ?? true)
        // Temporal upscaling: shift the projection by a sub-pixel offset each frame so MetalFX sees new samples.
        var jitter = SIMD2<Float>.zero
        // A camera cut (minimap jump, focus on a far unit) leaves nothing of last frame worth keeping.
        if let previousEye = targets.previousEye,
           distance(previousEye, eye) > max(40, frame.camera.distance * 0.5) {
            targets.resetHistory = true
            targets.nebula.invalidate()
        }
        targets.previousEye = eye
        targets.previousForward = forward
        let lensStrength = targets === liveTargets && cameraBlurEnabled && post.lensScale > 0
            ? CameraLens.strength(at: frame.camera) : 0
        let lensTime = CACurrentMediaTime()
        let frameInterval = targets.lastLensTime.map { lensTime - $0 } ?? 0
        targets.lastLensTime = lensTime
        let shutter = !isCut && frameInterval > 0 && frameInterval < 0.12
            ? Float(min(1, (1.0 / 120) / frameInterval)) * lensStrength : 0
        if let exposure {
            jitter = SIMD2(Self.halton(exposure.index + 1, base: 2), Self.halton(exposure.index + 1, base: 3)) - 0.5
        } else if targets.temporalScaler != nil {
            targets.jitterIndex = targets.jitterIndex % Self.jitterPhases + 1
            jitter = SIMD2(Self.halton(targets.jitterIndex, base: 2), Self.halton(targets.jitterIndex, base: 3)) - 0.5
        }
        let viewProj = float4x4.translation(SIMD3(2 * jitter.x / size.x, -2 * jitter.y / size.y, 0)) * motionViewProj
        let light = frame.lighting
        let eclipse = frame.eclipse
        let planet = frame.backdropPlanet?.directionAndRadius ?? .zero
        var uniforms = FrameUniforms(
            viewProj: viewProj, invViewProj: viewProj.inverse,
            cameraPos: SIMD4(eye, frame.time),
            sunDir: SIMD4(light.starDirection, frame.backdropSeed),
            sunColor: SIMD4(light.starColor, light.starIntensity),
            viewport: SIMD4(size.x, size.y, 1 / size.x, 1 / size.y),
            cameraRight: SIMD4(right, 0), cameraUp: SIMD4(up, 0),
            sunViewProj: matrix_identity_float4x4, sunShadow: .zero, sceneCounts: .zero,
            planet: planet,
            fillDir: SIMD4(light.fillDirection, light.discSharpness),
            fillColor: SIMD4(light.fillColor * light.fillStrength, 0),
            ambient: SIMD4(light.ambientColor * light.ambientStrength, 0),
            motionViewProj: motionViewProj, prevViewProj: targets.previousMotionViewProj ?? motionViewProj,
            jitter: SIMD4(jitter.x, jitter.y, 0, 0),
            skyBand: SIMD4(frame.sky.bandNormal, Float(frame.sky.floorKind.rawValue)),
            skyFloor: SIMD4(frame.sky.floorDirection, frame.sky.floorAngularRadius),
            skyFloorColor: SIMD4(frame.sky.floorColor, frame.sky.floorIntensity),
            skyFloorAccent: SIMD4(frame.sky.floorAccent, 0),
            skyLayers: SIMD4(frame.sky.debris, frame.sky.traffic, 0, 0),
            eclipseMoon: eclipse?.moon ?? .zero,
            sunTransmission: SIMD4(eclipse?.transmission ?? SIMD3(repeating: 1),
                                   sin(light.starAngularRadiusDegrees * .pi / 180)),
            eclipseLight: SIMD4(eclipse?.exposedLimb ?? light.starDirection, eclipse?.visibleFraction ?? 1))
        if planet.w > 0 {
            uniforms.bounceDir = planet
            uniforms.bounceColor = SIMD4(0.17, 0.23, 0.33, 0)
        } else if frame.sky.floorKind == .ringedGiant {
            uniforms.bounceDir = SIMD4(frame.sky.floorDirection, sin(frame.sky.floorAngularRadius))
            uniforms.bounceColor = SIMD4(frame.sky.floorColor * frame.sky.floorIntensity, 0)
        }
        if uniforms.bounceDir.w > 0 {
            let bearing = SIMD3(uniforms.bounceDir.x, uniforms.bounceDir.y, uniforms.bounceDir.z)
            let phaseAngle = acos(max(-1, min(1, dot(-bearing, light.starDirection))))
            let lit = (sin(phaseAngle) + (.pi - phaseAngle) * cos(phaseAngle)) / .pi
            let solidAngle = uniforms.bounceDir.w * uniforms.bounceDir.w
            uniforms.bounceColor *= SIMD4(light.starColor * (light.starIntensity * solidAngle * lit), 0)
        }
        targets.previousMotionViewProj = motionViewProj

        let sortedShips = frame.ships.sorted {
            if $0.mesh != $1.mesh { return $0.mesh < $1.mesh }
            return $0.castsShadow && !$1.castsShadow
        }
        var batches: [ShipBatch] = []
        for (index, draw) in sortedShips.enumerated() {
            if let last = batches.indices.last, batches[last].mesh == draw.mesh {
                batches[last].count += 1
                if draw.castsShadow { batches[last].shadowCount += 1 }
            } else {
                batches.append(ShipBatch(mesh: draw.mesh, start: index, count: 1,
                                         shadowCount: draw.castsShadow ? 1 : 0))
            }
        }
        let lighting = visiblePointLights(ships: sortedShips, batches: batches, combat: frame.combatLights,
                                           frustum: frustum, eye: frame.camera.eye)
        let lights = lighting.lights
        lastLightCount = lights.count
        let haze = visibleBeltHaze(frame, frustum: frustum)
        let tacticalZoom = min(1, max(0, (frame.camera.distance - 300) / 440))
        uniforms.ambient.w = tacticalZoom  // faction rim on hulls fades in toward strategic zoom
        let hazards = frame.hazards.filter { frustum.intersectsSphere($0.center, radius: $0.boundingRadius) }
            .sorted { distance($0.center, eye) - $0.boundingRadius < distance($1.center, eye) - $1.boundingRadius }
            .prefix(Self.hazardLimit)
            .map {
                var volume = $0
                volume.colorAndDensity.w *= 1 - 0.64 * tacticalZoom
                return volume
            }
        uniforms.sceneCounts.x = UInt32(lights.count)
        uniforms.sceneCounts.y = UInt32(haze.count)
        uniforms.sceneCounts.w = UInt32(hazards.count)
        let hasFroxelHazards = nebulaFroxelsEnabled && hazards.contains(where: \.usesFroxels)
        if hasFroxelHazards {
            let near = max(2, frame.camera.distance * 0.10)
            let far = max(3000, frame.camera.distance * 5)
            let slabBlend = min(1, max(0, (tacticalZoom - 0.68) / 0.29))
            uniforms.nebula = SIMD4(near, log(far / near), slabBlend, slabBlend >= 1 ? -1 : 1)
        }
        if frame.combatHazeLighting, !haze.isEmpty {
            var count = 0
            for (index, light) in lights.prefix(lighting.combatCount).enumerated() {
                guard haze.contains(where: { $0.overlapsSphere(light.position, radius: light.range) }) else { continue }
                uniforms.sceneCounts.z |= UInt32(1) << index
                count += 1
                if count == Self.hazeLightLimit { break }
            }
        }
        let underlays = beltHazeEnabled ? frame.underlays : frame.underlays + frame.beltUnderlays
        // Last frame's model matrix per hull, for motion vectors; hulls without an identity count as still.
        var models: [UInt64: float4x4] = [:]
        let prevModels = sortedShips.map { draw -> float4x4 in
            guard let id = draw.motionID else { return draw.instance.model }
            models[id] = draw.instance.model
            return targets.previousModels[id] ?? draw.instance.model
        }
        targets.previousModels = models
        var clusters = LightClusters(view: viewMatrix, halfHeight: halfHeight, aspect: aspect,
                                     renderSize: targets.targetSize, cameraDistance: frame.camera.distance,
                                     lights: lights.count)
        let shipBuffer, prevModelBuffer, scarBuffer, decalBuffer, shieldBuffer, beamBuffer, spriteBuffer: MTLBuffer?
        let lightBuffer, viewLightBuffer: MTLBuffer?
        do {
            shipBuffer = try upload(sortedShips.map(\.instance), into: &slot.ships, "ships")
            prevModelBuffer = try upload(prevModels, into: &slot.prevModels, "previous ship transforms")
            scarBuffer = try upload(frame.hullScars, into: &slot.hullScars, "hull scars")
            decalBuffer = try upload(underlays + frame.overlays, into: &slot.decals, "decals")
            shieldBuffer = try upload(frame.shields, into: &slot.shields, "shields")
            beamBuffer = try upload(frame.beams, into: &slot.beams, "beams")
            spriteBuffer = try upload(frame.sprites + frame.hud, into: &slot.sprites, "sprites")
            lightBuffer = try upload(lights.isEmpty ? [ModelPointLight(position: .zero, range: 0, color: .zero, intensity: 0)]
                                                    : lights, into: &slot.lights, "lights")
            // For the cluster pass: each light's centre in view space, and its range.
            viewLightBuffer = try upload(lights.isEmpty ? [SIMD4<Float>.zero] : lights.map { light in
                let p = viewMatrix * SIMD4(light.position, 1)
                return SIMD4(p.x, p.y, p.z, light.range)
            }, into: &slot.viewLights, "view-space lights")
            try ensureClusterBuffers(clusters)
        } catch {
            // Nothing is encoded yet: drop this frame rather than draw with a missing buffer.
            slots[frameIndex] = slot
            report("buffers", "Skipping frames: \(error)")
            inFlight.signal()
            return
        }
        slots[frameIndex] = slot
        let uniformBuffer = slot.uniforms

        let destination = presentationFrame.map { ($0.rendered, nil as CAMetalDrawable?) } ?? output()
        guard let (texture, drawable) = destination, let commands = queue.makeCommandBuffer() else {
            inFlight.signal()
            return
        }

        if sunShadows, let shipBuffer, batches.contains(where: { $0.shadowCount > 0 }),
           encodeSunShadow(commands, uniforms: uniformBuffer, ships: shipBuffer, batches: batches) {
            let projection = SunShadowProjection(camera: frame.camera, aspect: aspect, towardSun: light.starDirection,
                                                 resolution: Self.shadowSize)
            uniforms.sunViewProj = projection.matrix
            uniforms.sunShadow = SIMD4(1, 1 / Float(Self.shadowSize), projection.worldTexel, projection.depthPerTexel)
        }
        uniformBuffer.contents().copyMemory(from: &uniforms, byteCount: MemoryLayout<FrameUniforms>.stride)
        encodeLightClusters(commands, &clusters, lights: viewLightBuffer)
        var nebulaTexture = nebulaFroxels.empty
        if uniforms.nebula.w > 0, let lightBuffer, let counts = targets.clusterCounts, let indices = targets.clusterLights,
           let integrated = nebulaFroxels.encode(commands, history: targets.nebula, seed: frame.backdropSeed,
               range: uniforms.nebula, reset: photoCapture != nil || exposure != nil, uniforms: uniformBuffer, hazards: hazards,
               clusters: clusters, lights: lightBuffer, counts: counts, indices: indices, shadow: sunShadowMap) {
            nebulaTexture = integrated
        } else {
            targets.nebula.invalidate()
            if uniforms.nebula.w > 0 {
                uniforms.nebula.w = 0
                uniformBuffer.contents().copyMemory(from: &uniforms, byteCount: MemoryLayout<FrameUniforms>.stride)
            }
        }

        // The sky's gas and image-based lighting, baked when the map's sky changes.
        let particles = exposure?.particles ?? particlePool
        if frame.resetParticles { particles.encodeClear(commands) }
        particles.encodeStep(commands, bursts: frame.particleBursts, dt: frame.particleStep,
                             burstBuffer: &slots[frameIndex].particleBursts)

        sky.bake(commands, uniforms: uniformBuffer, sampler: linearClamp, key: SkyLighting.Key(
            seed: frame.backdropSeed, lighting: frame.lighting, planet: uniforms.planet, sky: frame.sky))

        // MARK: Scene (HDR)
        let scenePass = MTLRenderPassDescriptor()
        for (index, target) in [(1, targets.msaaMotion ?? targets.motionTarget!), (2, targets.reactiveTarget!)] {
            scenePass.colorAttachments[index].texture = target
            scenePass.colorAttachments[index].loadAction = .clear
            scenePass.colorAttachments[index].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
            scenePass.colorAttachments[index].storeAction = targets.temporalScaler != nil ? .store : .dontCare
        }
        if lensStrength > 0.0 {
            scenePass.colorAttachments[1].storeAction = targets.msaaMotion == nil ? .store : .multisampleResolve
            scenePass.colorAttachments[1].resolveTexture = targets.msaaMotion == nil ? nil : targets.motionTarget
        }
        if let sceneColor = targets.sceneColor {
            scenePass.colorAttachments[0].texture = sceneColor
            scenePass.colorAttachments[0].storeAction = .store
        } else if targets.msaaColor != nil {
            scenePass.colorAttachments[0].texture = targets.msaaColor
            scenePass.colorAttachments[0].resolveTexture = targets.hdr
            scenePass.colorAttachments[0].storeAction = .multisampleResolve
        } else {
            scenePass.colorAttachments[0].texture = targets.hdr // no anti-aliasing: draw straight into the HDR target
            scenePass.colorAttachments[0].storeAction = .store
        }
        scenePass.colorAttachments[0].loadAction = .clear
        scenePass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        if let msaa = targets.msaaLinearDepth {
            scenePass.colorAttachments[3].texture = msaa
            scenePass.colorAttachments[3].resolveTexture = targets.linearDepth
            scenePass.colorAttachments[3].storeAction = .multisampleResolve
        } else {
            scenePass.colorAttachments[3].texture = targets.linearDepth
            scenePass.colorAttachments[3].storeAction = .store
        }
        scenePass.colorAttachments[3].loadAction = .clear
        scenePass.colorAttachments[3].clearColor = MTLClearColor(red: 1e6, green: 0, blue: 0, alpha: 0)
        scenePass.depthAttachment.texture = targets.msaaDepth
        scenePass.depthAttachment.loadAction = .clear
        scenePass.depthAttachment.clearDepth = 1
        scenePass.depthAttachment.storeAction = targets.sceneDepth != nil ? .store : .dontCare

        guard let encoder = commands.makeRenderCommandEncoder(descriptor: scenePass) else {
            inFlight.signal()
            return
        }
        encoder.label = "Scene"
        encoder.setCullMode(.none)
        // Counter-clockwise front faces, as in glTF/OBJ and MeshBuilder. Ship shading flips the
        // normal on back faces, so this must match the meshes or lighting comes out inverted.
        encoder.setFrontFacing(.counterClockwise)
        encoder.setVertexBuffer(uniformBuffer, offset: 0, index: 2)
        encoder.setFragmentBuffer(uniformBuffer, offset: 0, index: 2)
        encoder.setFragmentTexture(nebulaTexture, index: 9)
        if hazards.isEmpty {
            var unused = HazardVolume(start: .zero, end: .zero, radius: 1, color: .zero)
            encoder.setFragmentBytes(&unused, length: MemoryLayout<HazardVolume>.stride, index: 7)
        } else {
            hazards.withUnsafeBytes { bytes in
                encoder.setFragmentBytes(bytes.baseAddress!, length: bytes.count, index: 7)
            }
        }
        if haze.isEmpty {
            var unused = BeltHazeVolume(start: .zero, end: .zero, radius: 1, color: .zero)
            encoder.setFragmentBytes(&unused, length: MemoryLayout<BeltHazeVolume>.stride, index: 5)
        } else {
            haze.withUnsafeBytes { bytes in
                encoder.setFragmentBytes(bytes.baseAddress!, length: bytes.count, index: 5)
            }
        }
        encoder.setFragmentBuffer(lightBuffer, offset: 0, index: 4)
        encoder.setFragmentBytes(&clusters, length: MemoryLayout<LightClusters>.stride, index: 10)
        encoder.setFragmentBuffer(targets.clusterCounts, offset: 0, index: 11)
        encoder.setFragmentBuffer(targets.clusterLights, offset: 0, index: 12)

        encoder.setRenderPipelineState(backdropPipeline)
        encoder.setDepthStencilState(depthOff)
        encoder.setFragmentTexture(sky.gas, index: 5)
        encoder.setFragmentTexture(sky.transmittance, index: 6)
        encoder.setFragmentTexture(sky.multipleScattering, index: 7)
        encoder.setFragmentSamplerState(linearClamp, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)

        if let decalBuffer, !underlays.isEmpty {
            encodeDecals(encoder, decalBuffer, range: 0..<underlays.count)
        }

        // Ships: one instanced draw per mesh part.
        if let shipBuffer {
            encoder.setRenderPipelineState(shipPipeline)
            encoder.setDepthStencilState(depthWrite)
            encoder.setVertexBuffer(shipBuffer, offset: 0, index: 1)
            encoder.setVertexBuffer(prevModelBuffer, offset: 0, index: 8)
            encoder.setFragmentBuffer(shipBuffer, offset: 0, index: 1)
            if let scarBuffer {
                encoder.setFragmentBuffer(scarBuffer, offset: 0, index: 6)
            } else {
                var unused = HullScar(position: .zero, radius: 0, normal: .zero, strength: 0)
                encoder.setFragmentBytes(&unused, length: MemoryLayout<HullScar>.stride, index: 6)
            }
            encoder.setFragmentSamplerState(linearClamp, index: 0)
            encoder.setFragmentTexture(sunShadowMap, index: 2)
            encoder.setFragmentTexture(sky.prefiltered, index: 6)
            encoder.setFragmentTexture(sky.irradiance, index: 7)
            encoder.setFragmentTexture(sky.brdf, index: 8)
            for batch in batches {
                let gpu = meshes.meshes[Int(batch.mesh)]
                encoder.setVertexBuffer(gpu.vertexBuffer, offset: 0, index: 0)
                for part in gpu.parts {
                    encoder.setFragmentTexture(part.texture ?? whiteTexture, index: 0)
                    encoder.setFragmentTexture(part.normalTexture ?? whiteTexture, index: 1)
                    encoder.setFragmentTexture(part.metallicRoughnessTexture ?? whiteTexture, index: 3)
                    encoder.setFragmentTexture(part.occlusionTexture ?? whiteTexture, index: 4)
                    encoder.setFragmentTexture(part.emissiveTexture ?? whiteTexture, index: 5)
                    // Normal scale, procedural rock detail, authored finish, occlusion strength.
                    var surfaceDetail = SIMD4<Float>(part.normalTexture == nil ? 0 : part.normalScale,
                                                     gpu.rockDetail ? 1 : 0,
                                                     part.metallicRoughnessTexture == nil ? 0 : 1,
                                                     part.occlusionTexture == nil ? 0 : part.occlusionStrength)
                    encoder.setFragmentBytes(&surfaceDetail, length: MemoryLayout<SIMD4<Float>>.stride, index: 3)
                    encoder.drawPrimitives(type: .triangle, vertexStart: part.start, vertexCount: part.count,
                                           instanceCount: batch.count, baseInstance: batch.start)
                }
            }
        }

        // Fog of war sits over the play plane, above hulls, below effects and markers.
        if let fog = frame.fog, let texture = updateFogTexture(fog) {
            var params = FogParams(rect: SIMD4(lowHalf: fog.origin, highHalf: fog.size),
                                   extra: SIMD4(12, 400, frame.time, fog.scoutingCoverage ? 1 : 0))
            encoder.setRenderPipelineState(fogPipeline)
            encoder.setDepthStencilState(depthTestOnly)
            encoder.setVertexBytes(&params, length: MemoryLayout<FogParams>.stride, index: 3)
            encoder.setFragmentBytes(&params, length: MemoryLayout<FogParams>.stride, index: 3)
            encoder.setFragmentTexture(texture, index: 0)
            encoder.setFragmentSamplerState(linearClamp, index: 0)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)
        }

        if let shieldBuffer {
            let gpu = meshes.meshes[Int(shieldMesh)]
            encoder.setRenderPipelineState(shieldPipeline)
            encoder.setDepthStencilState(depthTestOnly)
            encoder.setVertexBuffer(gpu.vertexBuffer, offset: 0, index: 0)
            encoder.setVertexBuffer(shieldBuffer, offset: 0, index: 1)
            encoder.setFragmentBuffer(shieldBuffer, offset: 0, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: gpu.vertexCount,
                                   instanceCount: frame.shields.count)
        }

        if let beamBuffer {
            encoder.setRenderPipelineState(beamPipeline)
            encoder.setDepthStencilState(depthTestOnly)
            encoder.setVertexBuffer(beamBuffer, offset: 0, index: 1)
            encoder.setFragmentBuffer(beamBuffer, offset: 0, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6, instanceCount: frame.beams.count)
        }

        if let spriteBuffer, !frame.sprites.isEmpty {
            encodeSprites(encoder, spriteBuffer, range: 0..<frame.sprites.count, depth: depthTestOnly)
        }
        particles.encodeDraw(encoder, depth: depthTestOnly, soft: softParticles)

        if let decalBuffer, !frame.overlays.isEmpty {
            encodeDecals(encoder, decalBuffer,
                         range: underlays.count..<(underlays.count + frame.overlays.count))
        }
        encoder.endEncoding()

        let resetTemporalHistory = targets.resetHistory
        // MARK: Temporal upscaling
        if let scaler = targets.temporalScaler, let sceneColor = targets.sceneColor, let sceneDepth = targets.sceneDepth {
            scaler.colorTexture = sceneColor
            scaler.depthTexture = sceneDepth
            scaler.motionTexture = targets.motionTarget
            scaler.reactiveMaskTexture = targets.reactiveTarget
            scaler.outputTexture = targets.hdr
            // The same offset the projection shifted the image by, in render pixels (x right, y down): checked
            // against a 4× MSAA native reference on a frozen frame, where the opposite sign blurs and shifts it.
            scaler.jitterOffsetX = jitter.x
            scaler.jitterOffsetY = jitter.y
            scaler.motionVectorScaleX = size.x
            scaler.motionVectorScaleY = size.y
            scaler.reset = targets.resetHistory
            targets.resetHistory = false
            scaler.encode(commandBuffer: commands)
        }
        let semaphore = inFlight
        let timer = gpuTimer
        func commit() {
            submitted = true
            commands.addCompletedHandler { cb in
                if cb.gpuEndTime > cb.gpuStartTime { timer.record((cb.gpuEndTime - cb.gpuStartTime) * 1000) }
                semaphore.signal()
                sampleCompleted?(cb.status == .completed)
            }
            commands.commit()
        }
        var sceneHDR = targets.hdr!
        if let exposure {
            cameraLens.sum(commands, sample: sceneHDR, into: exposure.buffer, index: exposure.index)
            if !exposure.isLast {
                commit()
                return
            }
            sceneHDR = cameraLens.finishExposure(commands, targets: targets.lens, source: exposure.buffer,
                depth: targets.linearDepth, sampler: linearClamp,
                params: LensPassParams(optics: SIMD4(frame.camera.distance, halfHeight, aspect, Self.apertureRatio),
                                       sampling: SIMD4(jitter.x / size.x, jitter.y / size.y, 0, 1)))
        } else if lensStrength > 0 {
            sceneHDR = cameraLens.encode(commands, targets: targets.lens, hdr: sceneHDR, depth: targets.linearDepth,
                motion: targets.motionTarget, sampler: linearClamp,
                params: LensPassParams(optics: SIMD4(frame.camera.distance, halfHeight, aspect, 0.012),
                                       sampling: SIMD4(jitter.x / size.x, jitter.y / size.y, shutter, lensStrength)))
        }

        // MARK: Bloom
        var params = PostParams(texel: .zero, settings: SIMD4(post.exposure * Self.exposureCalibration, post.bloomStrength,
                                                              post.vignette, frame.time))
        let lensScale = max(0, post.lensScale)
        params.lens = SIMD4(post.starSpikes, post.anamorphic, post.halation, post.grain) * lensScale
        params.lens2 = SIMD4(post.chromaticFringe * lensScale, size.x / max(size.y, 1), 0, 0)
        // The star's place on screen, for its diffraction spikes (unjittered, so the spikes hold still).
        let starClip = motionViewProj * SIMD4(frame.camera.eye + (eclipse?.exposedLimb ?? light.starDirection) * 15_000, 1)
        if starClip.w > 0 {
            let ndc = SIMD2(starClip.x, starClip.y) / starClip.w
            params.star = SIMD4(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, 1, 0.07)
        }
        params.starColor = SIMD4(light.starColor * light.starIntensity * sqrt(eclipse?.visibleFraction ?? 1), 0)
        if post.gradeEnabled {
            params.gradeShadow = SIMD4(frame.grade.shadowTint, frame.grade.saturation)
            params.gradeHighlight = SIMD4(frame.grade.highlightTint, frame.grade.warmth)
        }
        func fullscreen(_ label: String, into target: MTLTexture, load: MTLLoadAction,
                        pipeline: MTLRenderPipelineState, source: MTLTexture, extra: MTLTexture? = nil) {
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = target
            pass.colorAttachments[0].loadAction = load
            pass.colorAttachments[0].storeAction = .store
            guard let e = commands.makeRenderCommandEncoder(descriptor: pass) else { return }
            e.label = label
            e.setRenderPipelineState(pipeline)
            params.texel.x = 1 / Float(source.width)
            params.texel.y = 1 / Float(source.height)
            e.setFragmentBytes(&params, length: MemoryLayout<PostParams>.stride, index: 0)
            e.setFragmentTexture(source, index: 0)
            e.setFragmentTexture(extra, index: 1)
            e.setFragmentSamplerState(linearClamp, index: 0)
            e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            e.endEncoding()
        }
        fullscreen("Bloom prefilter", into: targets.bloomMips[0], load: .dontCare, pipeline: bloomPrefilterPipeline, source: sceneHDR)
        for i in 1..<targets.bloomMips.count {
            fullscreen("Bloom down \(i)", into: targets.bloomMips[i], load: .dontCare, pipeline: bloomDownPipeline, source: targets.bloomMips[i - 1])
        }
        for i in stride(from: targets.bloomMips.count - 1, to: 0, by: -1) {
            fullscreen("Bloom up \(i)", into: targets.bloomMips[i - 1], load: .load, pipeline: bloomUpPipeline, source: targets.bloomMips[i])
        }

        // MARK: Composite + HUD
        // The HUD gets its own pass over the finished image, so anything that works on the scene image alone
        // (frame interpolation, post effects) can slot in between. An EDR drawable gets the tone map stretched to
        // the display's headroom; screenshots of it come from a second, SDR composite.
        func drawHUD(into target: MTLTexture) {
            if let spriteBuffer, !frame.hud.isEmpty {
                encodeHUD(into: target, commands: commands, sprites: spriteBuffer, uniforms: uniformBuffer,
                          range: frame.sprites.count..<(frame.sprites.count + frame.hud.count))
            }
        }
        if let interpolation, let presentationFrame, let interpolatedOutput, let framePresenter,
           let displayCopy = displayCopyPipelines[interpolatedOutput.format] {
            compose(sceneHDR, into: texture, commands: commands, params: &params,
                    edrOutput: interpolatedOutput.format == Self.edrFormat)
            let effect = interpolation.effect
            let reset = interpolation.reset || resetTemporalHistory || isCut || frameInterval > 0.1
            effect.shouldResetHistory = reset
            effect.deltaTime = Float(frameInterval > 0 ? frameInterval : 1.0 / 60)
            effect.fieldOfView = frame.camera.fovY * 180 / .pi
            effect.nearPlane = RTSCamera.nearPlane
            effect.farPlane = frame.camera.farPlane
            effect.jitterOffsetX = jitter.x
            effect.jitterOffsetY = jitter.y
            effect.colorTexture = presentationFrame.rendered
            effect.outputTexture = presentationFrame.generated
            // MetalFX stores the scene history during this encode. Both HUD passes follow it.
            effect.encode(commandBuffer: commands)
            interpolation.reset = false
            drawHUD(into: presentationFrame.rendered)
            if !reset { drawHUD(into: presentationFrame.generated) }
            let generation = framePresenter.currentGeneration
            commands.addCompletedHandler { commands in
                if commands.status == .completed {
                    framePresenter.present(presentationFrame, generated: !reset, output: interpolatedOutput,
                                           pipeline: displayCopy, generation: generation)
                } else {
                    presentationFrame.available.signal()
                }
            }
            commit()
            return
        }
        func finish(into target: MTLTexture) {
            compose(sceneHDR, into: target, commands: commands, params: &params)
            drawHUD(into: target)
        }
        finish(into: texture)
        var captureSource = texture
        if texture.pixelFormat != Renderer.colorFormat, photoCapture != nil || pendingCapture != nil {
            if sdrCapture?.width != texture.width || sdrCapture?.height != texture.height {
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: Renderer.colorFormat, width: texture.width,
                                                                 height: texture.height, mipmapped: false)
                d.usage = [.renderTarget, .shaderRead]
                d.storageMode = .private
                sdrCapture = device.makeTexture(descriptor: d)
            }
            if let sdrCapture {
                finish(into: sdrCapture)
                captureSource = sdrCapture
            }
        }

        if let photoCapture {
            photoEncoded = true
            encodeCapture(of: captureSource, in: commands, completion: photoCapture)
        } else if exposure == nil, let capture = pendingCapture {
            pendingCapture = nil
            encodeCapture(of: captureSource, in: commands, completion: capture)
        }

        if let drawable { commands.present(drawable) }
        commit()
    }

    /// Exposure, bloom, vignette and the tone map, from the HDR scene into `target`: SDR (8-bit sRGB, dithered) or
    /// EDR (float, shoulder up to `displayHeadroom`), by the target's format.
    private func compose(_ source: MTLTexture, into target: MTLTexture, commands: MTLCommandBuffer, params: inout PostParams,
                         edrOutput: Bool? = nil) {
        let floatTarget = target.pixelFormat == Renderer.edrFormat
        let edr = edrOutput ?? floatTarget
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        guard let e = commands.makeRenderCommandEncoder(descriptor: pass) else { return }
        e.label = edr ? "Composite (EDR)" : "Composite"
        e.setRenderPipelineState(floatTarget ? compositeEDRPipeline : compositePipeline)
        params.texel.x = 1 / Float(source.width)
        params.texel.y = 1 / Float(source.height)
        params.output = SIMD4(edr ? max(1, displayHeadroom) : 1, edr ? 0 : 1, 1 / Float(Renderer.bloomLevels), 0)
        e.setFragmentBytes(&params, length: MemoryLayout<PostParams>.stride, index: 0)
        e.setFragmentTexture(source, index: 0)
        e.setFragmentTexture(targets.bloomMips[0], index: 1)
        // A mid mip (already summed with the wider ones) for the anamorphic streak, and the widest for halation.
        e.setFragmentTexture(targets.bloomMips[min(2, targets.bloomMips.count - 1)], index: 2)
        e.setFragmentTexture(targets.bloomMips[targets.bloomMips.count - 1], index: 3)
        e.setFragmentSamplerState(linearClamp, index: 0)
        e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        e.endEncoding()
    }

    /// Screen-space and world-anchored HUD sprites, drawn over the final image.
    private func encodeHUD(into texture: MTLTexture, commands: MTLCommandBuffer, sprites: MTLBuffer,
                           uniforms: MTLBuffer, range: Range<Int>) {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = texture
        pass.colorAttachments[0].loadAction = .load
        pass.colorAttachments[0].storeAction = .store
        guard let e = commands.makeRenderCommandEncoder(descriptor: pass) else { return }
        e.label = "HUD"
        // Both formats take linear colour with 1.0 = SDR white, so the HUD sits at paper white on EDR displays.
        e.setRenderPipelineState(texture.pixelFormat == Renderer.edrFormat ? hudEDRPipeline : hudPipeline)
        e.setVertexBuffer(uniforms, offset: 0, index: 2)
        e.setVertexBuffer(sprites, offset: 0, index: 1)
        e.setFragmentBuffer(sprites, offset: 0, index: 1)
        e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6, instanceCount: range.count,
                         baseInstance: range.lowerBound)
        e.endEncoding()
    }

    private struct FogParams {
        var rect: SIMD4<Float>   // origin.xy, size.xy (sim plane)
        var extra: SIMD4<Float>  // x = plane height, y = margin beyond the map, z = time
    }

    /// Uploads the fog grid (recreating the texture when its size changes).
    private func updateFogTexture(_ fog: FogOverlay) -> MTLTexture? {
        guard fog.width > 0, fog.height > 0, fog.cells.count == fog.width * fog.height else { return nil }
        if fogTexture?.width != fog.width || fogTexture?.height != fog.height {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm, width: fog.width, height: fog.height,
                                                             mipmapped: false)
            d.usage = .shaderRead
            d.storageMode = .shared
            fogTexture = device.makeTexture(descriptor: d)
        }
        fog.cells.withUnsafeBytes {
            fogTexture?.replace(region: MTLRegionMake2D(0, 0, fog.width, fog.height), mipmapLevel: 0,
                                withBytes: $0.baseAddress!, bytesPerRow: fog.width)
        }
        return fogTexture
    }

    private func encodeDecals(_ encoder: MTLRenderCommandEncoder, _ decals: MTLBuffer, range: Range<Int>) {
        encoder.setRenderPipelineState(decalPipeline)
        encoder.setDepthStencilState(depthTestOnly)
        encoder.setVertexBuffer(decals, offset: 0, index: 1)
        encoder.setFragmentBuffer(decals, offset: 0, index: 1)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6,
                               instanceCount: range.count, baseInstance: range.lowerBound)
    }

    private func encodeSprites(_ encoder: MTLRenderCommandEncoder, _ sprites: MTLBuffer, range: Range<Int>,
                               depth: MTLDepthStencilState) {
        encoder.setRenderPipelineState(spritePipeline)
        encoder.setDepthStencilState(depth)
        var soft = SIMD4<Float>(softParticles ? 1 : 0, 0, 0, 0)
        encoder.setFragmentBytes(&soft, length: MemoryLayout<SIMD4<Float>>.stride, index: 9)
        encoder.setVertexBuffer(sprites, offset: 0, index: 1)
        encoder.setFragmentBuffer(sprites, offset: 0, index: 1)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6,
                               instanceCount: range.count, baseInstance: range.lowerBound)
    }

    // MARK: Frame capture (screenshots, visual regression)

    private var pendingCapture: (@Sendable (CGImage?) -> Void)?

    /// Captures the next presented frame. The view must have `framebufferOnly = false`.
    public func captureNextFrame(_ completion: @escaping @Sendable (CGImage?) -> Void) {
        pendingCapture = completion
    }

    private func encodeCapture(of texture: MTLTexture, in commands: MTLCommandBuffer,
                               completion: @escaping @Sendable (CGImage?) -> Void) {
        let width = texture.width, height = texture.height
        let bytesPerRow = (width * 4 + 255) & ~255
        guard let buffer = device.makeBuffer(length: bytesPerRow * height, options: .storageModeShared),
              let blit = commands.makeBlitCommandEncoder() else {
            completion(nil)
            return
        }
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(),
                  sourceSize: MTLSize(width: width, height: height, depth: 1),
                  to: buffer, destinationOffset: 0, destinationBytesPerRow: bytesPerRow,
                  destinationBytesPerImage: bytesPerRow * height)
        blit.endEncoding()
        commands.addCompletedHandler { completed in
            guard completed.status == .completed else { return completion(nil) }
            let data = Data(bytes: buffer.contents(), count: bytesPerRow * height) as CFData
            let image = CGDataProvider(data: data).flatMap { provider in
                CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                        bytesPerRow: bytesPerRow, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                        bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder32Little.rawValue
                            | CGImageAlphaInfo.noneSkipFirst.rawValue),
                        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
            }
            completion(image)
        }
    }
}
