import Metal
import simd

struct LensPassParams {
    var optics: SIMD4<Float> // focus distance, tan(vertical FOV/2), aspect, aperture/focus distance
    var sampling: SIMD4<Float> // source jitter in UV, shutter fraction, strength
}

@MainActor
final class CameraLens {
    final class Targets {
        var tileMax: MTLTexture?
        var bokeh: MTLTexture?
        var resolved: MTLTexture?
        var shutterHorizontal: MTLTexture?
        var shutterResolved: MTLTexture?
    }

    private let device: MTLDevice
    private var pipelines: Pipelines!

    struct Pipelines {
        let velocity: MTLComputePipelineState
        let accumulate: MTLComputePipelineState
        let bokeh: MTLRenderPipelineState
        let resolve: MTLRenderPipelineState
        let filterShutter: MTLRenderPipelineState
    }

    init(device: MTLDevice) { self.device = device }

    static func makePipelines(device: MTLDevice, library: MTLLibrary, bokeh: MTLRenderPipelineState,
                              resolve: MTLRenderPipelineState, filterShutter: MTLRenderPipelineState) throws -> Pipelines {
        guard let velocity = library.makeFunction(name: "lens_tile_max"),
              let accumulate = library.makeFunction(name: "lens_accumulate") else {
            throw RendererError.pipeline("Missing camera lens compute function")
        }
        return try Pipelines(velocity: device.makeComputePipelineState(function: velocity),
                             accumulate: device.makeComputePipelineState(function: accumulate),
                             bokeh: bokeh, resolve: resolve, filterShutter: filterShutter)
    }

    func use(_ pipelines: Pipelines) { self.pipelines = pipelines }

    nonisolated static func strength(at camera: RTSCamera) -> Float {
        func smooth(_ value: Float, from start: Float, to end: Float) -> Float {
            let t = min(1, max(0, (value - start) / (end - start)))
            return t * t * (3 - 2 * t)
        }
        return (1 - smooth(camera.pitch, from: 0.34, to: 0.52))
            * (1 - smooth(camera.distance, from: 175, to: 310))
    }

    func encode(_ commands: MTLCommandBuffer, targets: Targets, hdr: MTLTexture, depth: MTLTexture,
                motion: MTLTexture, sampler: MTLSamplerState, params: LensPassParams) -> MTLTexture {
        if targets.resolved?.width != hdr.width || targets.resolved?.height != hdr.height
            || targets.tileMax?.width != (motion.width + 15) / 16 || targets.tileMax?.height != (motion.height + 15) / 16 {
            targets.tileMax = makeTexture("Lens tile velocities", format: .rg16Float,
                                         width: (motion.width + 15) / 16, height: (motion.height + 15) / 16,
                                         usage: [.shaderRead, .shaderWrite])
            targets.bokeh = makeTexture("Half-resolution bokeh", format: Renderer.hdrFormat,
                                       width: (hdr.width + 1) / 2, height: (hdr.height + 1) / 2,
                                       usage: [.renderTarget, .shaderRead])
            targets.resolved = makeTexture("Cinematic lens HDR", format: Renderer.hdrFormat, width: hdr.width,
                                           height: hdr.height, usage: [.renderTarget, .shaderRead])
        }
        guard let tileMax = targets.tileMax, let gathered = targets.bokeh, let resolved = targets.resolved,
              let compute = commands.makeComputeCommandEncoder() else { return hdr }
        compute.label = "Lens tile-max velocity"
        compute.setComputePipelineState(pipelines.velocity)
        compute.setTexture(motion, index: 0)
        compute.setTexture(tileMax, index: 1)
        dispatch(compute, width: tileMax.width, height: tileMax.height)
        compute.endEncoding()

        guard pass(commands, "Half-resolution gather bokeh", to: gathered, pipeline: pipelines.bokeh, inputs: [hdr, depth],
                   sampler: sampler, params: params),
              pass(commands, "Reconstruct cinematic lens", to: resolved, pipeline: pipelines.resolve,
                   inputs: [hdr, depth, motion, tileMax, gathered], sampler: sampler, params: params) else { return hdr }
        return resolved
    }

    /// Reconstruct the spaces between aperture samples on out-of-focus surfaces and point highlights.
    func finishExposure(_ commands: MTLCommandBuffer, targets: Targets, source: MTLTexture, depth: MTLTexture,
                        sampler: MTLSamplerState, params: LensPassParams) -> MTLTexture {
        let width = source.width, height = source.height
        if targets.shutterHorizontal?.width != width || targets.shutterHorizontal?.height != height {
            targets.shutterHorizontal = makeTexture("Shutter reconstruction X", format: Renderer.hdrFormat,
                                                    width: width, height: height, usage: [.renderTarget, .shaderRead])
            targets.shutterResolved = makeTexture("Shutter reconstruction Y", format: Renderer.hdrFormat,
                                                  width: width, height: height, usage: [.renderTarget, .shaderRead])
        }
        var vertical = params
        vertical.sampling.z = 1
        guard let horizontal = targets.shutterHorizontal, let resolved = targets.shutterResolved,
              pass(commands, "Resolve shutter X", to: horizontal, pipeline: pipelines.filterShutter, inputs: [source, depth],
                   sampler: sampler, params: params),
              pass(commands, "Resolve shutter Y", to: resolved, pipeline: pipelines.filterShutter, inputs: [horizontal, depth],
                   sampler: sampler, params: vertical) else { return source }
        return resolved
    }

    private func pass(_ commands: MTLCommandBuffer, _ label: String, to target: MTLTexture, pipeline: MTLRenderPipelineState,
                      inputs: [MTLTexture], sampler: MTLSamplerState, params: LensPassParams) -> Bool {
        let desc = MTLRenderPassDescriptor()
        desc.colorAttachments[0].texture = target
        desc.colorAttachments[0].loadAction = .dontCare
        desc.colorAttachments[0].storeAction = .store
        guard let encoder = commands.makeRenderCommandEncoder(descriptor: desc) else { return false }
        encoder.label = label
        encoder.setRenderPipelineState(pipeline)
        var p = params
        encoder.setFragmentBytes(&p, length: MemoryLayout<LensPassParams>.stride, index: 0)
        for (index, texture) in inputs.enumerated() { encoder.setFragmentTexture(texture, index: index) }
        encoder.setFragmentSamplerState(sampler, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        return true
    }

    func exposureBuffer(width: Int, height: Int) -> MTLTexture? {
        makeTexture("Photo exposure (linear HDR)", format: .rgba32Float, width: width, height: height,
                    usage: [.shaderRead, .shaderWrite])
    }

    func sum(_ commands: MTLCommandBuffer, sample: MTLTexture, into buffer: MTLTexture, index: Int) {
        guard let encoder = commands.makeComputeCommandEncoder() else { return }
        encoder.label = "Accumulate shutter sample"
        encoder.setComputePipelineState(pipelines.accumulate)
        var count = UInt32(index)
        encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 0)
        encoder.setTexture(sample, index: 0)
        encoder.setTexture(buffer, index: 1)
        dispatch(encoder, width: buffer.width, height: buffer.height)
        encoder.endEncoding()
    }

    private func dispatch(_ encoder: MTLComputeCommandEncoder, width: Int, height: Int) {
        encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
    }

    private func makeTexture(_ label: String, format: MTLPixelFormat, width: Int, height: Int,
                             usage: MTLTextureUsage) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
        d.storageMode = .private
        d.usage = usage
        let texture = device.makeTexture(descriptor: d)
        texture?.label = label
        return texture
    }
}
