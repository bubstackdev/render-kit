// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "RenderKit",
    platforms: [.macOS("27.0")],
    products: [
        .library(name: "RenderKit", targets: ["RenderKit"]),
    ],
    targets: [
        .target(name: "RenderKit", resources: [.copy("Shaders")]),
        .testTarget(name: "RenderKitTests", dependencies: ["RenderKit"]),
    ]
)
