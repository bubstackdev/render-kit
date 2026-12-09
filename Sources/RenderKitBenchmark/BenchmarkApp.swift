import AppKit
import Metal
import RenderKit

struct BenchmarkError: Error, CustomStringConvertible {
    let description: String

    init(_ description: String) {
        self.description = description
    }
}

func benchmarkExit(_ error: any Error) -> Never {
    FileHandle.standardError.write(Data("RenderKitBenchmark: \(error)\n".utf8))
    exit(EXIT_FAILURE)
}

private struct BenchmarkOptions {
    static let usage = """
        Usage: RenderKitBenchmark [--quick] [--out FILE] [--aa 0|1|2|4]
                                  [--render-scale 0.5...1] [--size WIDTHxHEIGHT]

        Defaults: MetalFX temporal (0), 0.67 render scale, 3200x1924 drawable.
        Values 1, 2 and 4 select raster sample counts. Quick mode runs a shortened sweep.
        Reports are written as Markdown and CSV. The benchmark opens a Metal window.
        """

    var quick = false
    var output: String?
    var antialiasing = 0
    var renderScale: Float = 0.67
    var drawableSize = CGSize(width: 3200, height: 1924)

    init(_ args: [String]) throws {
        var arguments = args.makeIterator()
        while let flag = arguments.next() {
            if flag == "--quick" {
                quick = true
                continue
            }
            guard ["--out", "--aa", "--render-scale", "--size"].contains(flag) else {
                throw BenchmarkError("Unknown option \(flag)\n\(Self.usage)")
            }
            guard let value = arguments.next(), !value.isEmpty, !value.hasPrefix("--") else {
                throw BenchmarkError("Missing value for \(flag)")
            }
            switch flag {
            case "--out":
                guard URL(fileURLWithPath: value).pathExtension.lowercased() == "md" else {
                    throw BenchmarkError("--out must name a Markdown (.md) file")
                }
                output = value
            case "--aa":
                guard let samples = Int(value), [0, 1, 2, 4].contains(samples) else {
                    throw BenchmarkError("--aa must be 0, 1, 2, or 4")
                }
                antialiasing = samples
            case "--render-scale":
                guard let scale = Float(value), (0.5...1).contains(scale) else {
                    throw BenchmarkError("--render-scale must be between 0.5 and 1")
                }
                renderScale = scale
            case "--size":
                let dimensions = value.lowercased().split(separator: "x", omittingEmptySubsequences: false)
                guard dimensions.count == 2,
                      let width = Int(dimensions[0]), let height = Int(dimensions[1]),
                      (1...16_384).contains(width), (1...16_384).contains(height) else {
                    throw BenchmarkError("--size must be WIDTHxHEIGHT with dimensions from 1 to 16384")
                }
                drawableSize = CGSize(width: width, height: height)
            default:
                break
            }
        }
    }
}

@MainActor
private final class BenchmarkDelegate: NSObject, NSApplicationDelegate {
    private let renderer: Renderer
    private let options: BenchmarkOptions
    private var window: NSWindow?

    init(renderer: Renderer, options: BenchmarkOptions) {
        self.renderer = renderer
        self.options = options
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let frame = NSRect(x: 0, y: 0, width: 1000, height: 600)
        let window = NSWindow(contentRect: frame, styleMask: [.titled, .closable],
                              backing: .buffered, defer: false)
        window.title = "RenderKit Triangle Benchmark"
        window.contentView = TriangleBenchmarkView(frame: frame, renderer: renderer, quick: options.quick,
                                                   outPath: options.output, drawableSize: options.drawableSize)
        window.center()
        window.makeKeyAndOrderFront(nil)
        self.window = window
        NSApp.activate()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        benchmarkExit(BenchmarkError("Benchmark canceled before it completed"))
    }
}

@main
private enum BenchmarkApp {
    @MainActor
    static func main() {
        let args = Array(CommandLine.arguments.dropFirst())
        if args == ["--help"] || args == ["-h"] {
            print(BenchmarkOptions.usage)
            return
        }
        do {
            let options = try BenchmarkOptions(args)
            guard let device = MTLCreateSystemDefaultDevice() else {
                throw BenchmarkError("No Metal device")
            }
            let renderer = try Renderer(device: device)
            renderer.sunShadows = false
            renderer.renderScale = options.renderScale
            let temporal = options.antialiasing == 0
            try renderer.setAntialiasing(temporalUpscaling: temporal,
                                         sampleCount: temporal ? Renderer.sampleCount : options.antialiasing)
            renderer.onFailure = { benchmarkExit(BenchmarkError($0)) }

            let app = NSApplication.shared
            let delegate = BenchmarkDelegate(renderer: renderer, options: options)
            app.setActivationPolicy(.regular)
            app.delegate = delegate
            withExtendedLifetime(delegate) { app.run() }
        } catch {
            benchmarkExit(error)
        }
    }
}
