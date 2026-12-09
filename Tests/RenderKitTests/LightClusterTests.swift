import Metal
import Testing
import simd
@testable import RenderKit

/// Clustered lighting (#158), run on the GPU: a fragment shades only its cluster's lights, so every light that
/// reaches a point must be listed in that point's cluster. A miss is a visible seam.
@Suite struct LightClusterTests {
    @Test func everyLightReachingAPointIsInItsCluster() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { return }
        let library = try Renderer.makeShaderLibrary(device: device)
        let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "cluster_lights")!)

        // A battle seen from 600 units: 600 lights of 5 to 40 units over a 900-unit patch around the focus.
        let size = SIMD2(1280, 720)
        let fovY: Float = 0.8, aspect = Float(size.x) / Float(size.y)
        let eye = SIMD3<Float>(0, 380, 465), focus = SIMD3<Float>(0, 0, 0)
        let view = float4x4.lookAt(eye: eye, target: focus, up: SIMD3(0, 1, 0))
        let clusters = LightClusters(view: view, halfHeight: tan(fovY / 2), aspect: aspect, renderSize: size,
                                     cameraDistance: distance(eye, focus), lights: 600)
        // Seeded, so a failure reproduces.
        var rng = SplitMix64(seed: 158)
        let lights: [SIMD4<Float>] = (0..<600).map { _ in
            let world = SIMD3<Float>(.random(in: -450...450, using: &rng), .random(in: -20...40, using: &rng),
                                     .random(in: -450...450, using: &rng))
            let p = view * SIMD4(world, 1)
            return SIMD4(p.x, p.y, p.z, .random(in: 5...40, using: &rng))
        }
        let viewLights = device.makeBuffer(bytes: lights, length: lights.count * 16, options: .storageModeShared)!
        let counts = device.makeBuffer(length: clusters.clusterCount * 4, options: .storageModeShared)!
        let indices = device.makeBuffer(length: clusters.clusterCount * LightClusters.maxLightsPerCluster * 2,
                                        options: .storageModeShared)!
        let busiest = device.makeBuffer(length: 4, options: .storageModeShared)!

        var gpuTimes: [Double] = []
        for _ in 0..<12 {
            memset(busiest.contents(), 0, 4)
            let commands = queue.makeCommandBuffer()!
            clusters.encode(commands, pipeline: pipeline, viewLights: viewLights, counts: counts, indices: indices,
                            busiest: busiest)
            commands.commit()
            commands.waitUntilCompleted()
            gpuTimes.append((commands.gpuEndTime - commands.gpuStartTime) * 1000)
        }
        let busiestCluster = Int(busiest.contents().load(as: UInt32.self))
        print("LIGHT CLUSTERS  \(clusters.clusterCount) clusters, 600 lights: GPU \(gpuTimes.sorted()[6]) ms (median),"
              + " busiest cluster \(busiestCluster)")
        #expect(busiestCluster <= LightClusters.maxLightsPerCluster, "the test scene should not overflow a cluster")

        let countList = counts.contents().assumingMemoryBound(to: UInt32.self)
        let indexList = indices.contents().assumingMemoryBound(to: UInt16.self)
        var checked = 0
        for sample in 0..<4000 {
            // Half the points anywhere in view (on a random pixel at a random depth); half inside a random light,
            // where its cluster's edges are tested hardest.
            let pixel: SIMD2<Float>, depth: Float
            if sample.isMultiple(of: 2) {
                pixel = SIMD2(.random(in: 0..<Float(size.x), using: &rng), .random(in: 0..<Float(size.y), using: &rng))
                depth = .random(in: 50...2500, using: &rng)
            } else {
                let light = lights[Int.random(in: 0..<lights.count, using: &rng)]
                var offset = SIMD3<Float>(repeating: 1)
                while length(offset) > 1 {
                    offset = SIMD3(.random(in: -1...1, using: &rng), .random(in: -1...1, using: &rng),
                                   .random(in: -1...1, using: &rng))
                }
                let p = SIMD3(light.x, light.y, light.z) + offset * light.w * 0.999
                depth = -p.z
                let ndc = SIMD2(p.x / (depth * clusters.frustum.x), p.y / (depth * clusters.frustum.y))
                pixel = SIMD2((ndc.x + 1) / 2 * Float(size.x), (1 - ndc.y) / 2 * Float(size.y))
                guard pixel.x >= 0, pixel.x < Float(size.x), pixel.y >= 0, pixel.y < Float(size.y), depth > 1 else {
                    continue
                }
            }
            let ndc = SIMD2(pixel.x / Float(size.x) * 2 - 1, 1 - pixel.y / Float(size.y) * 2)
            let point = SIMD3(ndc.x * clusters.frustum.x * depth, ndc.y * clusters.frustum.y * depth, -depth)
            let cluster = clusters.cluster(pixel: pixel, depth: depth)
            let listed = Set((0..<Int(countList[cluster])).map { Int(indexList[cluster * LightClusters.maxLightsPerCluster + $0]) })
            for (i, light) in lights.enumerated()
            where distance(SIMD3(light.x, light.y, light.z), point) < light.w {
                checked += 1
                #expect(listed.contains(i), "light \(i) reaches pixel \(pixel) at depth \(depth) but its cluster misses it")
            }
        }
        print("LIGHT CLUSTERS  checked \(checked) light-point pairs")
        #expect(checked > 1000, "the sample should hit lit points")
    }
}

/// A small seeded generator (SplitMix64), so the sampled lights and points are the same every run.
private struct SplitMix64: RandomNumberGenerator {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
