import simd
import Testing
@testable import RenderKit

@Suite struct StrategicZoomTests {
    @Test func overviewFitsAllCornersAtDifferentRotationsAndAspectRatios() throws {
        for aspect: Float in [0.75, 1.6, 2.35] {
            for yaw: Float in [0, 0.56, 1.57, 3.0] {
                var camera = RTSCamera()
                camera.bounds = SIMD2(3600, 1900)
                camera.yaw = yaw
                camera.focus = SIMD2(940, -600)
                var zoom = StrategicZoom()
                zoom.zoom(&camera, factor: 100, anchor: SIMD2(0.2, -0.3), aspect: aspect)
                #expect(camera.focus == .zero)
                #expect(zoom.iconBlend(at: camera.distance, limit: camera.maxDistance) == 1)
                for x: Float in [-1800, 1800] {
                    for y: Float in [-950, 950] {
                        let projected = try #require(camera.project(worldPosition(SIMD2(x, y)), aspect: aspect))
                        #expect(max(abs(projected.x), abs(projected.y)) <= 0.841)
                    }
                }
            }
        }
    }

    @Test func zoomPinsTheCursorBeforeCenteringAndRestoresTheClosePitch() throws {
        var camera = RTSCamera()
        var zoom = StrategicZoom()
        camera.pitch = 0.64
        camera.distance = 610
        let pointer = SIMD2<Float>(0.25, 0.20)
        let before = try #require(camera.planePoint(ndc: pointer, aspect: 1.6))
        zoom.zoom(&camera, factor: 2.0, anchor: pointer, aspect: 1.6)
        let after = try #require(camera.planePoint(ndc: pointer, aspect: 1.6))
        #expect(distance(before, after) < 0.1)
        #expect(camera.pitch > 0.64)
        zoom.zoom(&camera, factor: 0.5, anchor: pointer, aspect: 1.6)
        #expect(abs(camera.pitch - 0.64) < 0.001)
    }

    @Test func openingViewFitsAnOffCenterFormationOnANarrowScreen() throws {
        var camera = RTSCamera()
        camera.focus = SIMD2(1050, 390)
        let halfExtents = SIMD2<Float>(150, 95)
        let aspect: Float = 0.72
        camera.distance = max(520, camera.distanceToFitPlane(
            halfExtents: halfExtents, aspect: aspect, pitch: camera.pitch, coverage: 0.60))

        for x in [-halfExtents.x, halfExtents.x] {
            for y in [-halfExtents.y, halfExtents.y] {
                let corner = worldPosition(camera.focus + SIMD2(x, y))
                let projected = try #require(camera.project(corner, aspect: aspect))
                #expect(max(abs(projected.x), abs(projected.y)) <= 0.601)
            }
        }
    }
}
