import simd
import Testing
@testable import RenderKit

struct BeltHazeTests {
    @Test func combatLightBoundsFollowARotatedBelt() {
        let belt = BeltHazeVolume(start: .zero, end: SIMD2(100, 100), radius: 10, color: .one)
        let perpendicular = normalize(SIMD2<Float>(1, -1))
        let center = SIMD2<Float>(50, 50)
        #expect(belt.overlapsSphere(worldPosition(center + perpendicular * 19, altitude: 3), radius: 5))
        #expect(!belt.overlapsSphere(worldPosition(center + perpendicular * 24, altitude: 3), radius: 5))
        #expect(!belt.overlapsSphere(worldPosition(center, altitude: 20), radius: 4))
        #expect(!belt.overlapsSphere(worldPosition(SIMD2(124, 124), altitude: 3), radius: 5))
    }
}
