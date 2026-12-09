import CoreGraphics
import Metal
import Testing
@testable import RenderKit

/// Anti-aliasing changes and target or buffer allocation commit whole or not at all, and failures degrade (keep the
/// old mode, drop to a cheaper one, or skip a frame) instead of crashing (#103).
@MainActor
@Suite(.serialized)
struct RendererRecoveryTests {
    private let renderer: Renderer
    private let output: MTLTexture
    private let failures = Failures()

    final class Failures {
        var messages: [String] = []
    }

    init() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        renderer = try Renderer(device: device)
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: Renderer.colorFormat, width: 320, height: 200,
                                                         mipmapped: false)
        d.usage = [.renderTarget, .shaderRead]
        d.storageMode = .private
        output = try #require(device.makeTexture(descriptor: d))
        let failures = failures
        renderer.onFailure = { failures.messages.append($0) }
    }

    /// Renders one photo of an empty scene; nil when the frame was skipped.
    private func render() async -> CGImage? {
        let frame = FrameData(camera: RTSCamera(), time: 1, backdropSeed: 0.3)
        let box = ImageBox()
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            renderer.capturePhoto(frame, into: output) { image in
                box.image = image
                done.resume()
            }
        }
        return box.image
    }

    final class ImageBox: @unchecked Sendable { var image: CGImage? }

    @Test func switchesBetweenEveryModeWhileRendering() async throws {
        let modes: [(temporal: Bool, samples: Int)] = [(false, 1), (false, 2), (false, 4), (true, 4), (false, 2),
                                                       (false, 1), (true, 4), (false, 4)]
        for mode in modes {
            try renderer.setAntialiasing(temporalUpscaling: mode.temporal, sampleCount: mode.samples)
            if mode.temporal, renderer.usesTemporalUpscaling {
                #expect(renderer.sampleCount == 1)
            } else {
                #expect(renderer.sampleCount == mode.samples)
            }
            #expect(await render() != nil, "\(mode) should render")
        }
        #expect(failures.messages.isEmpty)
    }

    @Test func refusesUnsupportedSampleCountsAndKeepsTheMode() async throws {
        try renderer.setAntialiasing(temporalUpscaling: false, sampleCount: 2)
        #expect(throws: RendererError.self) { try renderer.setAntialiasing(temporalUpscaling: false, sampleCount: 3) }
        #expect(renderer.antialiasing == Antialiasing(temporal: false, samples: 2))
        #expect(await render() != nil)
    }

    @Test func pipelineFailureKeepsThePreviousModeAndReportsOnce() async throws {
        try renderer.setAntialiasing(temporalUpscaling: false, sampleCount: 4)
        #expect(await render() != nil)
        renderer.failPipelines = true
        #expect(throws: RendererError.self) { try renderer.setAntialiasing(temporalUpscaling: false, sampleCount: 1) }
        #expect(throws: RendererError.self) { try renderer.setAntialiasing(temporalUpscaling: false, sampleCount: 2) }
        #expect(renderer.antialiasing == Antialiasing(temporal: false, samples: 4))
        #expect(failures.messages.count == 1)
        // The surviving pipelines still match the targets.
        #expect(await render() != nil)
        #expect(throws: RendererError.self) { try renderer.reloadShaders() }
        #expect(await render() != nil)
    }

    @Test func targetFailureDropsToCheaperAntialiasing() async throws {
        try renderer.setAntialiasing(temporalUpscaling: false, sampleCount: 4)
        renderer.failTextures = { $0 == "MSAA color" }
        #expect(await render() != nil)
        #expect(renderer.antialiasing == Antialiasing(temporal: false, samples: 1))
        #expect(failures.messages.count == 1)
    }

    @Test func temporalTargetFailureFallsBackToNoAntialiasing() async throws {
        try renderer.setAntialiasing(temporalUpscaling: true, sampleCount: 4)
        guard renderer.usesTemporalUpscaling else { return }
        renderer.failTextures = { $0 == "Scene color" }
        #expect(await render() != nil)
        #expect(renderer.antialiasing == Antialiasing(temporal: false, samples: 1))
    }

    @Test func skipsFramesWhenNoTargetsFitAndRecovers() async throws {
        try renderer.setAntialiasing(temporalUpscaling: false, sampleCount: 2)
        renderer.failTextures = { _ in true }
        #expect(await render() == nil)
        #expect(await render() == nil)
        #expect(failures.messages.count == 2, "one for dropping quality, one for skipping: \(failures.messages)")
        renderer.failTextures = { _ in false }
        #expect(await render() != nil)
    }

    @Test func bufferFailureSkipsTheFrameAndRecovers() async throws {
        renderer.failBuffers = true
        #expect(await render() == nil)
        #expect(await render() == nil)
        #expect(failures.messages.count == 1)
        renderer.failBuffers = false
        #expect(await render() != nil)
    }
}
