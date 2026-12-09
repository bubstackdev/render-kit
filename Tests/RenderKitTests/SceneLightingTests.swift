import simd
import Testing
@testable import RenderKit

@Suite struct SceneLightingTests {
    @Test func defaultMatchesTheLightingBeforeMapsCouldSetIt() {
        let light = SceneLighting.default
        #expect(simd_distance(light.starDirection, normalize(SIMD3<Float>(0.72, 0.59, -0.37))) < 1e-6)
        #expect(light.starColor == SIMD3(1.0, 0.93, 0.82))
        #expect(light.starIntensity == 2.4)
        #expect(simd_distance(light.fillDirection, normalize(SIMD3<Float>(0.5, 0.25, -0.6))) < 1e-6)
        #expect(light.fillColor * light.fillStrength == SIMD3<Float>(0.25, 0.35, 0.55) * 0.9)
        #expect(light.ambientColor * light.ambientStrength == SIMD3(repeating: 1))
        #expect(light.discSharpness == 1)
        #expect(FrameData(camera: RTSCamera(), time: 0, backdropSeed: 0).lighting == .default)
    }

    @Test func widerStarsSoftenTheDiscAndHighlights() {
        var light = SceneLighting.default
        light.starAngularRadiusDegrees = 2
        #expect(light.discSharpness == 0.25)
        light.starAngularRadiusDegrees = 0.5
        #expect(light.discSharpness == 4)
    }

    @Test func blackbodyColorsRunFromRedToBlue() {
        let ember = blackbodyColor(kelvin: 2000)
        let sunlike = blackbodyColor(kelvin: 6600)
        let blue = blackbodyColor(kelvin: 20000)
        for c in [ember, sunlike, blue] {
            #expect(abs(c.max() - 1) < 1e-5)
            #expect(c.min() >= 0)
        }
        #expect(ember.x == 1 && ember.z < 0.05)
        #expect(sunlike.min() > 0.95)
        #expect(blue.z == 1 && blue.x < 0.75)
        #expect(blackbodyColor(kelvin: 100) == blackbodyColor(kelvin: 1000))
    }
}
