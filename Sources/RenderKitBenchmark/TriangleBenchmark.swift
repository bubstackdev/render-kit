import AppKit
import Foundation
import MetalKit
import QuartzCore
import RenderKit
import simd

/// Sweeps a synthetic fleet through RenderKit to measure how scene cost scales with mesh density and instance count.
///  1. Sweep: N ships of a test hull with T triangles, for a grid of N and T; GPU ms per frame (median, p95) and CPU
///     draw-call wall time.
///  2. Model: least-squares fit of GPU ms ≈ base + perTriangle·(N·T) + perShip·N.
///  3. Budget: for a "very large battle" mix of classes, the largest per-class triangle counts (keeping the classes'
///     ratios) that fit 120 fps and 60 fps with half the frame left for effects and post.
///  4. Check: render that battle at the 60 fps budget and report its real frame time.
/// Run a release build on an idle machine. The Markdown and CSV report records load, build, and drawable size.
@MainActor
final class TriangleBenchmarkView: MTKView, MTKViewDelegate {
    struct Config { var triangles: Int; var ships: Int }
    struct Result { var config: Config; var actualTriangles: Int; var gpuMedian: Double; var gpuP95: Double; var cpuMedian: Double }

    /// A battle mix: class, count, triangle weight relative to a frigate.
    static let battle: [(name: String, count: Int, weight: Double)] = [
        ("fighter", 400, 0.25), ("frigate", 600, 1), ("cruiser", 200, 2.5), ("capital", 24, 8), ("station", 60, 6),
    ]

    private let renderer: Renderer
    private let quick: Bool
    private let outPath: String
    private var configs: [Config] = []
    private var results: [Result] = []
    private var index = 0
    private var frameIndex = 0
    private var cpuSamples: [Double] = []
    private var mesh: (id: Int32, triangles: Int)?
    private let warmup: Int, measured: Int
    private var checking: [(id: Int32, triangles: Int)]?
    private var checkOmission: String?
    private var checkResult: Result?
    private let started = Date()
    private let load: Double

    init(frame: NSRect, renderer: Renderer, quick: Bool, outPath: String?, drawableSize: CGSize) {
        self.renderer = renderer
        self.quick = quick
        warmup = quick ? 5 : 30
        measured = quick ? 10 : 120
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
        self.outPath = outPath ?? ".build/benchmarks/triangles-\(quick ? "quick-" : "")\(stamp).md"
        var loads = [Double](repeating: 0, count: 3)
        load = getloadavg(&loads, 3) > 0 ? loads[0] : -1
        super.init(frame: frame, device: renderer.device)
        autoResizeDrawable = false
        self.drawableSize = drawableSize
        colorPixelFormat = Renderer.colorFormat
        depthStencilPixelFormat = .invalid
        sampleCount = 1
        preferredFramesPerSecond = 120
        delegate = self
        let triangles = quick ? [500, 5_000] : [500, 2_000, 5_000, 10_000, 25_000, 50_000, 100_000]
        let ships = quick ? [50, 200] : [100, 300, 600, 1_000, 2_000]
        // Skip what's obviously too slow to be useful (over ~250 M triangles a frame).
        configs = triangles.flatMap { t in ships.filter { t * $0 <= 250_000_000 }.map { Config(triangles: t, ships: $0) } }
        print(String(format: "Triangle benchmark: %d configurations, load average %.2f%@", configs.count, load,
                     load > 2 ? " — the machine isn't quiet; results will be pessimistic" : ""))
    }

    @available(*, unavailable)
    required init(coder: NSCoder) { fatalError() }

    nonisolated func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
    nonisolated func draw(in view: MTKView) { MainActor.assumeIsolated { tick() } }

    // MARK: Frames

    /// `count` instances of `mesh` in a square grid that fills the view, seen from above at a slant.
    private func frameData(_ groups: [(mesh: Int32, count: Int, scale: Float)]) -> FrameData {
        let total = groups.reduce(0) { $0 + $1.count }
        let side = max(1, Int(Double(total).squareRoot().rounded(.up)))
        let spacing: Float = 26
        var camera = RTSCamera()
        camera.bounds = SIMD2(repeating: Float(side) * spacing * 2 + 400)
        camera.focus = .zero
        camera.maxDistance = 100_000
        camera.distance = Float(side) * spacing * 0.95 + 120
        var f = FrameData(camera: camera, time: Float(frameIndex) / 120, backdropSeed: 3)
        var i = 0
        for g in groups {
            for _ in 0..<g.count {
                let x = (Float(i % side) - Float(side) / 2) * spacing, z = (Float(i / side) - Float(side) / 2) * spacing
                let heading = Float(i % 17) * 0.37
                f.ships.append(ShipDraw(mesh: g.mesh, instance: ShipInstance(
                    model: float4x4.translation(SIMD3(x, 4, z)) * float4x4.rotationY(heading) * float4x4.scale(g.scale),
                    color: SIMD4(0.4, 0.65, 1, 0), accent: SIMD4(0.9, 0.9, 0.9, 1))))
                i += 1
            }
        }
        return f
    }

    private func tick() {
        if let checking {
            let groups = zip(Self.battle, checking).map { shipClass, mesh in
                (mesh: mesh.id, count: shipClass.count, scale: Float(6 * shipClass.weight.squareRoot()))
            }
            measure(frameData(groups)) { gpu, p95, cpu in
                let tris = zip(Self.battle, checking).reduce(0) { $0 + $1.0.count * $1.1.triangles }
                self.checkResult = Result(config: Config(triangles: tris, ships: Self.battle.reduce(0) { $0 + $1.count }),
                                          actualTriangles: tris, gpuMedian: gpu, gpuP95: p95, cpuMedian: cpu)
                self.finish()
            }
            return
        }
        guard index < configs.count else { return startCheck() }
        let c = configs[index]
        if mesh == nil || mesh!.triangles == 0 || frameIndex == 0 { mesh = renderer.meshes.benchmarkHull(triangles: c.triangles) }
        measure(frameData([(mesh!.id, c.ships, 6)])) { gpu, p95, cpu in
            let r = Result(config: c, actualTriangles: self.mesh!.triangles, gpuMedian: gpu, gpuP95: p95, cpuMedian: cpu)
            self.results.append(r)
            print(String(format: "  %6d tris × %5d ships = %6.1f M tris: GPU %6.2f ms (p95 %6.2f), CPU draw %5.2f ms",
                         r.actualTriangles, c.ships, Double(r.actualTriangles * c.ships) / 1e6, gpu, p95, cpu))
            self.index += 1
        }
    }

    /// Warm up, then time `measured` frames of `data`; calls `done` with GPU median, GPU p95 and CPU median (ms).
    private func measure(_ data: FrameData, done: @escaping (Double, Double, Double) -> Void) {
        let t0 = CACurrentMediaTime()
        renderer.draw(data, in: self)
        let cpu = (CACurrentMediaTime() - t0) * 1000
        frameIndex += 1
        if frameIndex == warmup { _ = renderer.gpuTimer.drain(); cpuSamples.removeAll() }
        if frameIndex > warmup { cpuSamples.append(cpu) }
        guard frameIndex >= warmup + measured else { return }
        // (The last frame or two may still be in flight; their timings land in the next config's warm-up and are dropped.)
        let gpu = renderer.gpuTimer.drain()
        let samples = gpu.isEmpty ? [Double.nan] : gpu.sorted()
        let cpuSorted = cpuSamples.sorted()
        frameIndex = 0
        done(samples[samples.count / 2], samples[min(samples.count - 1, Int(Double(samples.count) * 0.95))], cpuSorted[cpuSorted.count / 2])
    }

    // MARK: Model and budget

    /// GPU ms ≈ base + a·(million triangles) + b·(thousand ships), least squares over the sweep.
    private func fit() -> (base: Double, perMTri: Double, perKShip: Double) {
        let rows = results.filter { $0.gpuMedian.isFinite }
        guard rows.count >= 3 else { return (0, 0, 0) }
        // Normal equations for 3 unknowns.
        var ata = [[Double]](repeating: [0, 0, 0], count: 3), atb = [0.0, 0, 0]
        for r in rows {
            let x = [1, Double(r.actualTriangles * r.config.ships) / 1e6, Double(r.config.ships) / 1000]
            for i in 0..<3 { for j in 0..<3 { ata[i][j] += x[i] * x[j] }; atb[i] += x[i] * r.gpuMedian }
        }
        // Gaussian elimination.
        var m = ata, v = atb
        for c in 0..<3 {
            let p = (c..<3).max { abs(m[$0][c]) < abs(m[$1][c]) }!
            m.swapAt(c, p); v.swapAt(c, p)
            guard abs(m[c][c]) > 1e-12 else { return (0, 0, 0) }
            for r in 0..<3 where r != c {
                let k = m[r][c] / m[c][c]
                for j in 0..<3 { m[r][j] -= k * m[c][j] }
                v[r] -= k * v[c]
            }
        }
        // Costs can't be negative; a negative fit means too few or too noisy samples (flagged in the report).
        if (0..<3).contains(where: { v[$0] / m[$0][$0] < 0 }) { fitWasClamped = true }
        return (max(0, v[0] / m[0][0]), max(0, v[1] / m[1][1]), max(0, v[2] / m[2][2]))
    }

    /// The raw fit had a negative term (noise): say so in the report.
    private var fitWasClamped = false

    /// Per-class triangle budgets for the battle mix within `frameMs` (geometry gets half the frame).
    private func budget(frameMs: Double) -> [Int] {
        let model = fit()
        let ships = Double(Self.battle.reduce(0) { $0 + $1.count })
        let geometryMs = frameMs * 0.5 - model.base - model.perKShip * ships / 1000
        guard model.perMTri > 0, geometryMs > 0 else { return Self.battle.map { _ in 0 } }
        let millionTris = geometryMs / model.perMTri
        let weightSum = Self.battle.reduce(0) { $0 + Double($1.count) * $1.weight }
        let frigate = millionTris * 1e6 / weightSum
        let budgets = Self.battle.map { frigate * $0.weight }
        guard budgets.allSatisfy({ $0.isFinite && $0 < Double(Int.max) }) else {
            return Self.battle.map { _ in 0 }
        }
        return budgets.map { Int($0 / 100) * 100 }
    }

    private func startCheck() {
        let b = budget(frameMs: 1000 / 60)
        guard !quick else {
            checkOmission = "Quick mode skips the mixed-fleet check."
            return finish()
        }
        guard b.allSatisfy({ $0 > 0 }) else { return finish() }
        let total = zip(Self.battle, b).reduce(0.0) { $0 + Double($1.0.count) * Double($1.1) }
        let largestSweep = results.map { $0.config.ships * $0.actualTriangles }.max() ?? 0
        guard total <= Double(largestSweep) else {
            checkOmission = "The fitted mixed-fleet workload exceeds the largest measured sweep point."
            return finish()
        }
        checking = b.map { renderer.meshes.benchmarkHull(triangles: $0) }
        frameIndex = 0
        print("Checking the 60 fps budget in a mixed battle…")
    }

    // MARK: Report

    private func finish() {
        let model = fit()
        let at120 = budget(frameMs: 1000 / 120), at60 = budget(frameMs: 1000 / 60)
        let size = drawableSize
        var md = """
        # Triangle budget benchmark

        - Date: \(ISO8601DateFormatter().string(from: Date()))  ·  run time \(Int(Date().timeIntervalSince(started))) s\(quick ? "  ·  **quick (smoke test) — not a real measurement**" : "")
        - Machine: \(Self.machine())  ·  GPU: \(renderer.device.name)
        - Build: \(Self.buildKind)  ·  drawable \(Int(size.width))×\(Int(size.height))  ·  anti-aliasing \(renderer.usesTemporalUpscaling ? "MetalFX temporal" : "MSAA \(renderer.sampleCount)×")  ·  render scale \(renderer.renderScale)
        - Load average at start: \(String(format: "%.2f", load))\(load > 2 ? " (**not quiet**: results pessimistic)" : "")

        ## Sweep (GPU ms per frame; one test hull, ships filling the view)

        | Triangles/ship | Ships | M tris/frame | GPU median | GPU p95 | CPU draw wall time |
        |---:|---:|---:|---:|---:|---:|

        """
        for r in results {
            md += String(format: "| %d | %d | %.1f | %.2f | %.2f | %.2f |\n", r.actualTriangles, r.config.ships,
                         Double(r.actualTriangles * r.config.ships) / 1e6, r.gpuMedian, r.gpuP95, r.cpuMedian)
        }
        if fitWasClamped { md += "\n> The fit had a negative term (too few or too noisy samples); it was clamped to zero. Treat the budgets as rough.\n" }
        md += String(format: """

        ## Model

        GPU ms ≈ %.2f + %.3f × (million triangles) + %.3f × (thousand ships)

        ## Budgets for a very large battle

        Battle: %@. Geometry gets half the frame (the rest: effects, bloom, composite, HUD).

        | Class | Count | Triangles @120 fps | Triangles @60 fps |
        |---|---:|---:|---:|

        """, model.base, model.perMTri, model.perKShip,
           Self.battle.map { "\($0.count) \($0.name)s" }.joined(separator: ", "))
        for (i, b) in Self.battle.enumerated() {
            md += "| \(b.name) | \(b.count) | \(at120[i]) | \(at60[i]) |\n"
        }
        if let c = checkResult {
            md += String(format: "\nCheck: that battle at the 60 fps budgets (%.1f M triangles, %d ships) rendered at GPU %.2f ms median (p95 %.2f); the budget allows %.1f ms for geometry.\n",
                         Double(c.actualTriangles) / 1e6, c.config.ships, c.gpuMedian, c.gpuP95, 1000.0 / 60 * 0.5)
        }
        if let checkOmission { md += "\n\(checkOmission)\n" }
        md += "\nCPU draw wall time includes drawable and display waits. A few GPU timings can still be in flight at each cutoff. Raw data are in the adjacent CSV.\n"
        var csv = "triangles,ships,mtris,gpu_median_ms,gpu_p95_ms,cpu_draw_wall_median_ms\n"
        for r in results {
            csv += String(format: "%d,%d,%.3f,%.4f,%.4f,%.4f\n", r.actualTriangles, r.config.ships,
                          Double(r.actualTriangles * r.config.ships) / 1e6, r.gpuMedian, r.gpuP95, r.cpuMedian)
        }
        let url = URL(fileURLWithPath: outPath)
        let csvURL = url.deletingPathExtension().appendingPathExtension("csv")
        do {
            guard results.allSatisfy({ $0.gpuMedian.isFinite && $0.gpuP95.isFinite }),
                  checkResult.map({ $0.gpuMedian.isFinite && $0.gpuP95.isFinite }) != false else {
                throw BenchmarkError("A configuration did not produce GPU timings")
            }
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try md.write(to: url, atomically: true, encoding: .utf8)
            try csv.write(to: csvURL, atomically: true, encoding: .utf8)
            print("Wrote \(url.path) and \(csvURL.path)")
            NSApp.terminate(nil)
        } catch {
            benchmarkExit(error)
        }
    }

    static var buildKind: String {
        #if DEBUG
        return "debug (use -c release for real numbers)"
        #else
        return "release"
        #endif
    }

    static func machine() -> String {
        var size = 0
        sysctlbyname("hw.model", nil, &size, nil, 0)
        var model = [CChar](repeating: 0, count: max(size, 1))
        sysctlbyname("hw.model", &model, &size, nil, 0)
        let cores = ProcessInfo.processInfo.activeProcessorCount
        let memory = ProcessInfo.processInfo.physicalMemory / 1_073_741_824
        let bytes = model.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) }
        return "\(String(decoding: bytes, as: UTF8.self)), \(cores) cores, \(memory) GB"
    }
}
