// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "RenderKit",
    platforms: [.macOS("27.0")],
    products: [
        .library(name: "RenderKit", targets: ["RenderKit"]),
        .executable(name: "RenderKitBenchmark", targets: ["RenderKitBenchmark"]),
    ],
    targets: [
        .target(name: "RenderKit", resources: [.copy("Shaders")]),
        .executableTarget(name: "RenderKitBenchmark", dependencies: ["RenderKit"]),
        .testTarget(name: "RenderKitTests", dependencies: ["RenderKit"]),
    ]
)
