import Foundation
import MetalFX
import QuartzCore
import Synchronization

/// MetalFX owns its previous scene image. The presentation frames have independent storage so
/// the render queue can move on while a separate queue waits for display drawables.
final class FrameInterpolation {
    // A frame's textures are handed from the render queue to the presentation queue. The GPU
    // completion handlers and the semaphore prevent concurrent access or premature reuse.
    final class Frame: @unchecked Sendable {
        let rendered: MTLTexture
        let generated: MTLTexture
        let available = DispatchSemaphore(value: 1)

        init(rendered: MTLTexture, generated: MTLTexture) {
            self.rendered = rendered
            self.generated = generated
        }
    }

    let effect: MTLFXFrameInterpolator
    let frames: [Frame]
    let depth: MTLTexture
    let width: Int
    let height: Int
    var reset = true

    init?(device: MTLDevice, depth: MTLTexture, motion: MTLTexture, width: Int, height: Int, frameCount: Int) {
        let descriptor = MTLFXFrameInterpolatorDescriptor()
        descriptor.inputWidth = depth.width
        descriptor.inputHeight = depth.height
        descriptor.outputWidth = width
        descriptor.outputHeight = height
        descriptor.colorTextureFormat = .rgba16Float
        descriptor.outputTextureFormat = .rgba16Float
        descriptor.depthTextureFormat = depth.pixelFormat
        descriptor.motionTextureFormat = motion.pixelFormat
        descriptor.requiresPrevColorTexture = false
        guard let effect = descriptor.makeFrameInterpolator(device: device),
              depth.usage.contains(effect.depthTextureUsage),
              motion.usage.contains(effect.motionTextureUsage) else { return nil }

        func image(_ label: String, usage: MTLTextureUsage) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width,
                                                              height: height, mipmapped: false)
            d.storageMode = .private
            d.usage = usage
            let texture = device.makeTexture(descriptor: d)
            texture?.label = label
            return texture
        }
        let imageUsage: MTLTextureUsage = [.renderTarget, .shaderRead]
        var frames: [Frame] = []
        for _ in 0..<frameCount {
            guard let rendered = image("Rendered display frame", usage: [imageUsage, effect.colorTextureUsage]),
                  let generated = image("Generated display frame", usage: [imageUsage, effect.outputTextureUsage])
            else { return nil }
            frames.append(Frame(rendered: rendered, generated: generated))
        }
        effect.isDepthReversed = false
        effect.contentWidth = depth.width
        effect.contentHeight = depth.height
        effect.aspectRatio = Float(width) / Float(height)
        effect.depthTexture = depth
        effect.motionTexture = motion
        effect.motionVectorScaleX = Float(motion.width)
        effect.motionVectorScaleY = Float(motion.height)
        self.effect = effect
        self.frames = frames
        self.depth = depth
        self.width = width
        self.height = height
    }
}

final class FramePresenter: Sendable {
    // The worker only acquires drawables. The view continues to own layer configuration on the main actor.
    struct Output: @unchecked Sendable {
        let layer: CAMetalLayer
        let format: MTLPixelFormat
        let measure: Bool
    }

    private let queue: MTLCommandQueue
    private let worker = DispatchQueue(label: "armada.frame-presentation", qos: .userInteractive)
    private let generation = Mutex(0)
    private let samples = Mutex([(time: Double, generated: Bool)]())
    var currentGeneration: Int { generation.withLock { $0 } }

    init?(device: MTLDevice) {
        guard let queue = device.makeCommandQueue() else { return nil }
        self.queue = queue
        queue.label = "Frame presentation"
    }

    func discardPendingFrames() { generation.withLock { $0 += 1 } }

    func drainSamples() -> [(time: Double, generated: Bool)] {
        samples.withLock { samples in
            let result = samples
            samples = []
            return result
        }
    }

    func present(_ frame: FrameInterpolation.Frame, generated: Bool, output: Output,
                 pipeline: MTLRenderPipelineState, generation: Int) {
        worker.async {
            let copies = DispatchGroup()
            copies.enter()
            if generated {
                copies.enter()
                self.present(frame.generated, generated: true, output: output, pipeline: pipeline,
                             generation: generation, completion: { copies.leave() })
            }
            self.present(frame.rendered, generated: false, output: output, pipeline: pipeline,
                         generation: generation, completion: { copies.leave() })
            copies.notify(queue: .global(qos: .userInteractive)) { frame.available.signal() }
        }
    }

    private func present(_ image: MTLTexture, generated: Bool, output: Output,
                         pipeline: MTLRenderPipelineState, generation: Int, completion: @escaping @Sendable () -> Void) {
        autoreleasepool {
            var submitted = false
            defer { if !submitted { completion() } }
            guard currentGeneration == generation, let drawable = output.layer.nextDrawable(),
                  currentGeneration == generation, drawable.texture.pixelFormat == output.format,
                  drawable.texture.width == image.width, drawable.texture.height == image.height,
                  let commands = queue.makeCommandBuffer() else { return }
            Self.copy(image, into: drawable.texture, pipeline: pipeline, commands: commands)
            submitted = self.generation.withLock { current in
                guard current == generation else { return false }
                if output.measure {
                    drawable.addPresentedHandler { drawable in
                        guard drawable.presentedTime > 0 else { return }
                        self.samples.withLock { $0.append((drawable.presentedTime, generated)) }
                    }
                }
                commands.addCompletedHandler { _ in completion() }
                commands.present(drawable, afterMinimumDuration: 1.0 / 120)
                commands.commit()
                return true
            }
        }
    }

    private static func copy(_ source: MTLTexture, into target: MTLTexture, pipeline: MTLRenderPipelineState,
                             commands: MTLCommandBuffer) {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        guard let encoder = commands.makeRenderCommandEncoder(descriptor: pass) else { return }
        encoder.label = "Copy display frame"
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentTexture(source, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
    }
}
