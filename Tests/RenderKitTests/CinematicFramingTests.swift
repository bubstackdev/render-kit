import Testing
import simd
@testable import RenderKit

@Suite struct CinematicFramingTests {
    private func star(_ elevationDegrees: Float, bearing: Float = 0.7) -> SIMD3<Float> {
        let e = elevationDegrees * .pi / 180
        return SIMD3(cos(e) * cos(bearing), sin(e), cos(e) * sin(bearing))
    }

    @Test func pitchStaysInTheCinematicRange() {
        for elevation in stride(from: Float(-5), through: 70, by: 5) {
            let framed = CinematicFraming.frame(RTSCamera(), focus: .zero, distance: 260, towardLight: star(elevation))
            #expect(CinematicFraming.pitchRange.contains(framed.pitch))
        }
    }

    @Test func aLowStarLandsInFrameOffCentre() {
        // Graveway's and Kethra Drift's stars sit 17–19° up.
        for elevation: Float in [12, 17, 19] {
            let light = star(elevation)
            let framed = CinematicFraming.frame(RTSCamera(), focus: SIMD2(40, -30), distance: 260, towardLight: light)
            let far = framed.eye + light * 10_000
            guard let ndc = framed.project(far, aspect: 16 / 9) else {
                Issue.record("star behind the camera at \(elevation)°")
                continue
            }
            #expect(abs(ndc.x) < 0.95 && abs(ndc.y) < 1.0, "star at \(ndc) for \(elevation)°")
            #expect(abs(ndc.x) > 0.2, "star should sit off centre, got \(ndc.x)")
        }
    }

    @Test func keepsTheFocusAndSide() {
        let light = star(15)
        let right = CinematicFraming.frame(RTSCamera(), focus: SIMD2(5, 6), distance: 200, towardLight: light, side: 1)
        let left = CinematicFraming.frame(RTSCamera(), focus: SIMD2(5, 6), distance: 200, towardLight: light, side: -1)
        #expect(right.focus == SIMD2(5, 6) && right.distance == 200)
        let r = right.project(right.eye + light * 10_000, aspect: 16 / 9)!
        let l = left.project(left.eye + light * 10_000, aspect: 16 / 9)!
        #expect(r.x * l.x < 0)
    }
}
