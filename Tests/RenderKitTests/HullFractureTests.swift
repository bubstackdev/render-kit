import Metal
import Testing
@testable import RenderKit

@Suite struct HullFractureTests {
    @Test func slicesKeepTheExteriorMaterialAndAddInteriorFaces() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let library = MeshLibrary(device: device)
        let texture = try #require(device.makeTexture(descriptor: .texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false)))
        var hull = MeshBuilder()
        hull.box(center: .zero, half: SIMD3(1, 0.35, 0.48))
        let mesh = library.register("test:sliced-hull", hull.vertices, parts: [
            MeshPart(start: 0, count: hull.vertices.count, texture: texture, normalTexture: nil, normalScale: 0)
        ])

        let pieces = library.slicedHull(for: mesh)
        #expect(pieces.count == 2)
        #expect(library.slicedHull(for: mesh).map(\.mesh) == pieces.map(\.mesh))
        #expect(pieces[0].pivot.x < pieces[1].pivot.x)
        for piece in pieces {
            let fragment = library.meshes[Int(piece.mesh)]
            #expect(fragment.parts.count == 2)
            let exterior = try #require(fragment.parts.first)
            let cap = try #require(fragment.parts.last)
            #expect(exterior.texture === texture)
            #expect(cap.texture == nil)
            #expect(cap.start == exterior.count)
            #expect(cap.count > 0 && cap.count.isMultiple(of: 3))
            #expect(cap.start + cap.count == fragment.vertexCount)
        }
    }
}
