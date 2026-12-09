import Testing
@testable import RenderKit

@Suite struct CameraShakeTests {
    @Test func noTraumaLeavesTheCameraAlone() {
        let camera = RTSCamera()
        let shaken = CameraShake().apply(to: camera, time: 3.7)
        #expect(shaken.yaw == camera.yaw && shaken.pitch == camera.pitch && shaken.focus == camera.focus)
    }

    @Test func traumaShakesThenDecaysToRest() {
        var shake = CameraShake()
        shake.add(0.8)
        let camera = RTSCamera()
        let moved = (0..<20).contains { i in shake.apply(to: camera, time: Float(i) * 0.05).yaw != camera.yaw }
        #expect(moved)
        for _ in 0..<15 { shake.update(dt: 1.0 / 60) }
        #expect(abs(shake.trauma - (0.8 - CameraShake.decay * 0.25)) < 1e-4)
        for _ in 0..<60 { shake.update(dt: 1.0 / 60) }
        #expect(shake.trauma == 0)
        #expect(shake.apply(to: camera, time: 1.3).yaw == camera.yaw)
    }

    @Test func shakeScalesWithTraumaSquaredAndStaysSmall() {
        var light = CameraShake(), heavy = CameraShake()
        light.add(0.3)
        heavy.add(1)
        #expect(abs(light.intensity - 0.09) < 1e-5)
        let camera = RTSCamera()
        for i in 0..<200 {
            let t = Float(i) * 0.013
            #expect(abs(heavy.apply(to: camera, time: t).yaw - camera.yaw) <= CameraShake.maxYaw + 1e-6)
            #expect(abs(light.apply(to: camera, time: t).pitch - camera.pitch) <= CameraShake.maxPitch * 0.09 + 1e-6)
        }
    }

    @Test func noiseIsSmooth() {
        for i in 0..<400 {
            let t = Float(i) * 0.01
            #expect(abs(CameraShake.noise(t + 0.01, seed: 2) - CameraShake.noise(t, seed: 2)) < 0.05)
        }
    }

    @Test func distantEventsShakeLess() {
        #expect(CameraShake.falloff(distance: 0) == 1)
        #expect(CameraShake.falloff(distance: 520) < 0.35)
        #expect(CameraShake.falloff(distance: 1400) < 0.07)
    }
}
