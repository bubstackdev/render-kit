import Metal
import Testing
@testable import RenderKit

@Suite struct SkyLightingTests {
    @Test func allocatesTheBakedSkyTextures() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let sky = try SkyLighting(device: device)
        #expect(sky.gas.textureType == .typeCube && sky.gas.width == SkyLighting.gasSize)
        #expect(sky.environment.mipmapLevelCount > 1)
        #expect(sky.prefiltered.mipmapLevelCount == SkyLighting.prefilteredMips)
        #expect(sky.irradiance.width == SkyLighting.irradianceSize)
        #expect(sky.brdf.pixelFormat == .rg16Float)
    }

    @Test func aNewMapSkyNeedsABake() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let sky = try SkyLighting(device: device)
        let key = SkyLighting.Key(seed: 7, lighting: .default, planet: .zero, sky: .default)
        #expect(sky.needsBake(key))
        var brighter = key
        brighter.lighting.starIntensity = 3
        #expect(brighter != key)
        // A different lower sky (#159) is a different bake too.
        var giant = key
        giant.sky.floorKind = .ringedGiant
        #expect(giant != key)
    }
}
