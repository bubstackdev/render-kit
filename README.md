# RenderKit

RenderKit is a Swift and Metal renderer for space strategy games on macOS. It includes an RTS camera, model loading, scene and combat lighting, particles, tone mapping and bloom, and MetalFX where supported.

## Requirements

- macOS 27
- Swift 6.2 or newer and a macOS SDK that provides the MetalFX APIs used by the package
- A Metal-capable Mac for rendering and GPU tests

## Integration

Add this repository as a Swift package dependency and link the `RenderKit` library product. The host app owns the `MTKView` and keeps a `Renderer` alive across frames.

1. Create a `Renderer(device:)` with the same Metal device as the view.
2. Load assets with `renderer.meshes.loadModel(key:url:yawDegrees:)`. For model orientation, use Y up and +X forward, or set an import yaw. Mesh bounds and named hardpoints are normalized together.
3. Build a `FrameData` snapshot with the camera, model instances, lights, and effects for the current frame. Call `renderer.draw(_:in:)` from the view's draw callback. The host app supplies simulation, content, and effect timing.

The shader sources are SwiftPM resources, resolved through `Bundle.module`. Include the generated resource bundle with the app when distributing it.

## Development

Run `swift build` and `swift test`. Use `swift build -c release` to measure rendering performance. Changes to GPU passes or shader loading need a test run with a Metal device available to the process.

## Triangle benchmark

Run a four-configuration smoke test or a release sweep:

```sh
swift run -c release RenderKitBenchmark --quick
swift run -c release RenderKitBenchmark --out .build/benchmarks/triangles.md
```

The executable opens a window and renders synthetic fleets through RenderKit. It writes a Markdown report and a CSV with the sweep, GPU median and p95, and CPU draw-call wall time. The full run fits a cost model and checks its 60 fps geometry budget against a mixed fleet.

The defaults use MetalFX temporal upscaling at 67% and a 3200×1924 drawable. Pass `--aa 4 --render-scale 1` for the 4× MSAA comparison or `--size WIDTHxHEIGHT` to choose a drawable size. Keep the benchmark window visible while it runs.

See the [December 8, 2026 M5 Max baseline](Benchmarks/M5-Max-2026-12-08.md) for measured results.
