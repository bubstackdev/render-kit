import Metal
import Testing
@testable import RenderKit

/// The GPU particle pool (#157), run on the device: bursts spawn, live out their lives and die, delays hold
/// particles back, and a burst handed over too late to matter is skipped.
@Suite struct ParticlePoolTests {
    private func pool() throws -> (ParticlePool, MTLCommandQueue)? {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { return nil }
        let pool = try ParticlePool(device: device)
        pool.pipelines = try ParticlePool.makePipelines(device: device,
                                                        library: try Renderer.makeShaderLibrary(device: device), draw: nil)
        return (pool, queue)
    }

    private func step(_ pool: ParticlePool, _ queue: MTLCommandQueue, _ bursts: [ParticleBurst], dt: Float,
                      buffer: inout MTLBuffer?) -> Int {
        let commands = queue.makeCommandBuffer()!
        pool.encodeStep(commands, bursts: bursts, dt: dt, burstBuffer: &buffer)
        commands.commit()
        commands.waitUntilCompleted()
        return pool.liveCount
    }

    private func sparks(_ count: Int, life: Float = 1, age: Float = 0) -> ParticleBurst {
        ParticleBurst(.spark, count: count, at: .zero, direction: SIMD3(1, 0, 0), spread: 1, speed: 10, life: life,
                      hot: SIMD3(1, 1, 1), intensity: 1, width: 0.2, drag: 1, age: age, seed: 3)
    }

    @Test func burstsLiveTheirLivesThenDie() throws {
        guard let (pool, queue) = try pool() else { return }
        var buffer: MTLBuffer?
        #expect(step(pool, queue, [sparks(1000), sparks(500, life: 0.3)], dt: 0.1, buffer: &buffer) == 1500)
        #expect(step(pool, queue, [], dt: 0.3, buffer: &buffer) == 1000)
        #expect(step(pool, queue, [], dt: 0.7, buffer: &buffer) == 0)
    }

    @Test func delayedBurstsWaitAndLateOnesAreSkipped() throws {
        guard let (pool, queue) = try pool() else { return }
        var buffer: MTLBuffer?
        // Starts 0.5 s from now: spawned but not drawn until then.
        #expect(step(pool, queue, [sparks(200, age: -0.5)], dt: 0.1, buffer: &buffer) == 0)
        #expect(step(pool, queue, [], dt: 0.5, buffer: &buffer) == 200)
        // Made 2 s before this frame, with 1 s to live: nothing left of it.
        #expect(step(pool, queue, [sparks(300, age: 2)], dt: 0.1, buffer: &buffer) == 200)
    }

    @Test func aFullRingKeepsTheNewestParticles() throws {
        guard let (pool, queue) = try pool() else { return }
        var buffer: MTLBuffer?
        let many = (0..<3).map { _ in sparks(ParticlePool.capacity / 2, life: 5) }
        #expect(step(pool, queue, many, dt: 0.1, buffer: &buffer) == ParticlePool.capacity)
    }

    @Test func layoutsMatchTheShader() {
        #expect(MemoryLayout<GPUParticle>.stride == 80)
        #expect(MemoryLayout<GPUParticleBurst>.stride == 96)
        #expect(MemoryLayout<ParticleStep>.stride == 20)
    }
}
