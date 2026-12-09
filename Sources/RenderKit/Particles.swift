import Metal
import simd

/// A burst of particles for the GPU pool (#157): where it starts, which way it flies, how many. The GPU picks each
/// particle's direction, speed and life from these ranges, so the CPU sends one burst instead of one sprite per
/// particle per frame.
public struct ParticleBurst: Sendable {
    public enum Kind: Float, Sendable {
        /// A bright streak along its motion, hot colour cooling to `cool`.
        case spark = 0
        /// A dim, slower streak: a fleck of plating.
        case chip = 1
        /// A camera-facing puff that grows by `growth` times its size over its life and thins out.
        case smoke = 2
    }

    public var origin: SIMD4<Float>     // xyz, w = age at the end of this frame's step (negative = delayed)
    public var direction: SIMD4<Float>  // xyz = mean direction, w = weight of a random unit vector added
    public var speed: SIMD4<Float>      // x = speed, y = speed jitter, z = life, w = life jitter
    public var hot: SIMD4<Float>        // rgb, a = intensity (opacity for smoke)
    public var cool: SIMD4<Float>       // rgb, a = growth
    public var params: SIMD4<Float>     // x = kind, y = width or size, z = drag, w = seed
    /// How many particles; not sent to the GPU (it reads the prefix sums).
    public var count: Int

    /// - Parameters:
    ///   - spread: how far directions scatter around `direction` (a random unit vector of this length is added).
    ///   - speedJitter: each particle loses up to this fraction of `speed`.
    ///   - lifeJitter: each particle's life varies by up to this fraction either way.
    ///   - age: seconds since the burst started (negative to start later).
    public init(_ kind: Kind, count: Int, at origin: SIMD3<Float>, direction: SIMD3<Float>, spread: Float,
                speed: Float, speedJitter: Float = 0, life: Float, lifeJitter: Float = 0,
                hot: SIMD3<Float>, cool: SIMD3<Float>? = nil, intensity: Float, width: Float, growth: Float = 0,
                drag: Float = 0, age: Float = 0, seed: Float) {
        self.origin = SIMD4(origin, age)
        self.direction = SIMD4(direction, spread)
        self.speed = SIMD4(speed, speedJitter, life, lifeJitter)
        self.hot = SIMD4(hot, intensity)
        self.cool = SIMD4(cool ?? hot, growth)
        self.params = SIMD4(kind.rawValue, width, drag, seed)
        self.count = count
    }

    /// The longest any of its particles can live.
    public var maxLife: Float { speed.z * (1 + speed.w) }
}

/// The GPU side of a burst: the same fields, without the count.
struct GPUParticleBurst {
    var origin, direction, speed, hot, cool, params: SIMD4<Float>
}

/// One particle as the kernels store it (matches `Particle` in Main.metal).
struct GPUParticle {
    var position, velocity, hot, cool, params: SIMD4<Float>
}

/// Matches `ParticleStep` in Main.metal.
struct ParticleStep {
    var head: UInt32
    var capacity: UInt32
    var bursts: UInt32
    var spawned: UInt32
    var dt: Float
}

/// The particle ring on the GPU. Each frame: spawn this frame's bursts into the ring (oldest slots first, so a full
/// ring overwrites the particles closest to dying), move and age everything, list the live ones, and draw them all
/// with one indirect draw. Particles are cosmetic and never read back, except a live count for diagnostics.
final class ParticlePool {
    static let capacity = 1 << 17   // 131,072
    private static let threads = 256

    struct Pipelines {
        var emit: MTLComputePipelineState
        var update: MTLComputePipelineState
        var args: MTLComputePipelineState
        var draw: MTLRenderPipelineState?
    }

    var pipelines: Pipelines?
    let particles: MTLBuffer
    let alive: MTLBuffer
    private let counter: MTLBuffer
    let drawArguments: MTLBuffer
    private let stats: MTLBuffer
    private var head: UInt32 = 0
    /// Live particles (drawn) as of the last frame the GPU finished.
    var liveCount: Int { Int(stats.contents().load(as: UInt32.self)) }

    init(device: MTLDevice) throws {
        func buffer(_ label: String, _ length: Int, _ options: MTLResourceOptions = .storageModePrivate) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: length, options: options) else {
                throw RendererError.pipeline("Could not allocate \(label)")
            }
            b.label = label
            return b
        }
        particles = try buffer("Particles", MemoryLayout<GPUParticle>.stride * Self.capacity, .storageModeShared)
        // Shared so it starts zeroed (every slot dead) without a clear pass.
        memset(particles.contents(), 0, particles.length)
        alive = try buffer("Live particles", MemoryLayout<UInt32>.stride * Self.capacity)
        counter = try buffer("Particle counter", 16, .storageModeShared)
        memset(counter.contents(), 0, counter.length)
        drawArguments = try buffer("Particle draw", MemoryLayout<MTLDrawPrimitivesIndirectArguments>.stride)
        stats = try buffer("Particle stats", 16, .storageModeShared)
        memset(stats.contents(), 0, stats.length)
    }

    static func makePipelines(device: MTLDevice, library: MTLLibrary,
                              draw: MTLRenderPipelineState?) throws -> Pipelines {
        func kernel(_ name: String) throws -> MTLComputePipelineState {
            guard let f = library.makeFunction(name: name) else { throw RendererError.pipeline("Missing \(name)") }
            return try device.makeComputePipelineState(function: f)
        }
        return Pipelines(emit: try kernel("particle_emit"), update: try kernel("particle_update"),
                         args: try kernel("particle_args"), draw: draw)
    }

    /// Kills every particle (a zeroed slot is dead), for a replayed moment that brings its own.
    func encodeClear(_ commands: MTLCommandBuffer) {
        guard let blit = commands.makeBlitCommandEncoder() else { return }
        blit.label = "Clear particles"
        blit.fill(buffer: particles, range: 0..<particles.length, value: 0)
        blit.endEncoding()
        head = 0
    }

    /// Spawns `bursts`, then advances every particle by `dt` and lists the live ones. Encode before the scene pass.
    /// `burstBuffer` is this frame slot's upload buffer for the bursts.
    func encodeStep(_ commands: MTLCommandBuffer, bursts: [ParticleBurst], dt: Float, burstBuffer: inout MTLBuffer?) {
        guard let pipelines, let encoder = commands.makeComputeCommandEncoder() else { return }
        encoder.label = "Particles"
        var gpu: [GPUParticleBurst] = []
        var starts: [UInt32] = []
        var spawned = 0
        for b in bursts where b.count > 0 && spawned < Self.capacity && b.origin.w < b.maxLife {
            gpu.append(GPUParticleBurst(origin: b.origin, direction: b.direction, speed: b.speed, hot: b.hot,
                                        cool: b.cool, params: b.params))
            starts.append(UInt32(spawned))
            spawned = min(Self.capacity, spawned + b.count)
        }
        var step = ParticleStep(head: head, capacity: UInt32(Self.capacity), bursts: UInt32(gpu.count),
                                spawned: UInt32(spawned), dt: max(0, dt))
        if spawned > 0 {
            let burstBytes = MemoryLayout<GPUParticleBurst>.stride * gpu.count
            let startBytes = MemoryLayout<UInt32>.stride * (starts.count + 1)
            // Starts go after the bursts, at a 256-byte boundary.
            let startOffset = (burstBytes + 255) & ~255
            if burstBuffer == nil || burstBuffer!.length < startOffset + startBytes {
                burstBuffer = commands.device.makeBuffer(length: max(4096, (startOffset + startBytes) * 2),
                                                         options: .storageModeShared)
                burstBuffer?.label = "Particle bursts"
            }
            if let buffer = burstBuffer {
                gpu.withUnsafeBytes { buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: burstBytes) }
                starts.append(UInt32(spawned))
                starts.withUnsafeBytes {
                    (buffer.contents() + startOffset).copyMemory(from: $0.baseAddress!, byteCount: startBytes)
                }
                encoder.setComputePipelineState(pipelines.emit)
                encoder.setBuffer(particles, offset: 0, index: 0)
                encoder.setBuffer(buffer, offset: 0, index: 1)
                encoder.setBuffer(buffer, offset: startOffset, index: 2)
                encoder.setBytes(&step, length: MemoryLayout<ParticleStep>.stride, index: 3)
                encoder.dispatchThreads(MTLSize(width: spawned, height: 1, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: Self.threads, height: 1, depth: 1))
                head = UInt32((Int(head) + spawned) & (Self.capacity - 1))
            }
        }
        encoder.setComputePipelineState(pipelines.update)
        encoder.setBuffer(particles, offset: 0, index: 0)
        encoder.setBuffer(alive, offset: 0, index: 1)
        encoder.setBuffer(counter, offset: 0, index: 2)
        encoder.setBytes(&step, length: MemoryLayout<ParticleStep>.stride, index: 3)
        encoder.dispatchThreads(MTLSize(width: Self.capacity, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: Self.threads, height: 1, depth: 1))
        encoder.setComputePipelineState(pipelines.args)
        encoder.setBuffer(counter, offset: 0, index: 0)
        encoder.setBuffer(drawArguments, offset: 0, index: 1)
        encoder.setBuffer(stats, offset: 0, index: 2)
        encoder.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Draws the live particles into the scene pass (uniforms at buffer 2 and ion clouds at 7 are already bound).
    func encodeDraw(_ encoder: MTLRenderCommandEncoder, depth: MTLDepthStencilState, soft: Bool) {
        guard let draw = pipelines?.draw else { return }
        encoder.setRenderPipelineState(draw)
        encoder.setDepthStencilState(depth)
        var softness = SIMD4<Float>(soft ? 1 : 0, 0, 0, 0)
        encoder.setFragmentBytes(&softness, length: MemoryLayout<SIMD4<Float>>.stride, index: 9)
        encoder.setVertexBuffer(particles, offset: 0, index: 0)
        encoder.setVertexBuffer(alive, offset: 0, index: 1)
        encoder.drawPrimitives(type: .triangle, indirectBuffer: drawArguments, indirectBufferOffset: 0)
    }
}
