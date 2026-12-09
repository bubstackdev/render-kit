import simd
import Testing
@testable import RenderKit

struct SunShadowTests {
    private let towardSun = normalize(SIMD3<Float>(0.72, 0.59, -0.37))

    @Test func lightDepthIncreasesAwayFromTheSun() {
        var camera = RTSCamera()
        camera.focus = SIMD2(-1100, 55)
        let projection = SunShadowProjection(camera: camera, aspect: 1.6, towardSun: towardSun, resolution: 2048)
        let center = worldPosition(camera.focus)
        let focus = projection.matrix * SIMD4(center, 1)
        let closer = projection.matrix * SIMD4(center + towardSun * 20, 1)
        let farther = projection.matrix * SIMD4(center - towardSun * 20, 1)
        #expect(abs(focus.x) < 1 / 2048.0)
        #expect(abs(focus.y) < 1 / 2048.0)
        #expect(closer.z > 0 && closer.z < focus.z)
        #expect(farther.z < 1 && farther.z > focus.z)
    }

    @Test func fixedZoomKeepsTheShadowGridStillUnderSubTexelPanning() {
        var camera = RTSCamera()
        let initial = SunShadowProjection(camera: camera, aspect: 1.6, towardSun: towardSun, resolution: 2048)
        let right = normalize(cross(SIMD3<Float>(0, 1, 0), towardSun))
        camera.focus = simPosition(right * initial.worldTexel * 0.25)
        let panned = SunShadowProjection(camera: camera, aspect: 1.6, towardSun: towardSun, resolution: 2048)
        #expect(panned.matrix.columns.3.x == initial.matrix.columns.3.x)
        #expect(panned.matrix.columns.3.y == initial.matrix.columns.3.y)
    }
}
