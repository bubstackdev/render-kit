import simd
import Testing
@testable import RenderKit

struct ShutterTests {
    @Test func shutterSamplesStayInsideHistoryAtLive() throws {
        var history = PhotoHistory<Int, Int>()
        for i in 0...4 {
            let time = Double(i) * 0.05
            history.record(FrameData(camera: RTSCamera(), time: Float(time), backdropSeed: 0),
                           subjects: [i], trace: 0, at: time)
        }
        let times = history.shutterTimes(at: 0.2, duration: 0.05, count: 32)
        #expect(times.count == 32)
        #expect(try #require(times.first) > 0.15)
        #expect(try #require(times.last) < 0.2)
        let bracket = try #require(history.bracket(at: 0.175))
        #expect(bracket.earlier.subjects == [3])
        #expect(bracket.later.subjects == [4])
        #expect(abs(bracket.fraction - 0.5) < 0.0001)
    }

    @Test func shutterMatchesHullIdentityAcrossReordering() throws {
        func hull(_ id: UInt64, x: Float, heading: Float = 0) -> ShipDraw {
            let model = float4x4.translation(SIMD3(x, 0, 0)) * .rotationY(heading)
            var draw = ShipDraw(mesh: 3, instance: ShipInstance(model: model, color: .zero, accent: .zero))
            draw.motionID = id
            return draw
        }
        let camera = RTSCamera()
        var earlier = FrameData(camera: camera, time: 0, backdropSeed: 0)
        earlier.ships = [hull(10, x: 0), hull(11, x: 5)]
        var later = FrameData(camera: camera, time: 0.05, backdropSeed: 0)
        later.ships = [hull(11, x: 13), hull(10, x: 10, heading: .pi / 2)]
        let middle = FrameData.shutterSample(from: earlier, to: later, fraction: 0.5, camera: camera)
        let model = try #require(middle.ships.first { $0.motionID == 10 }).instance.model
        #expect(model.columns.3.x == 5)
        #expect(abs(model.columns.0.x - sqrt(0.5)) < 0.0001)
        #expect(middle.ships.first { $0.motionID == 11 }?.instance.model.columns.3.x == 9)
    }

    @Test func liveLensIsZeroAtTacticalPitchAndDistance() {
        var camera = RTSCamera()
        #expect(CameraLens.strength(at: camera) == 0)
        camera.distance = 120
        #expect(CameraLens.strength(at: camera) == 0)
        camera.pitch = 0.25
        #expect(CameraLens.strength(at: camera) == 1)
        camera.distance = 520
        #expect(CameraLens.strength(at: camera) == 0)
    }
}
