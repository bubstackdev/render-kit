import Testing
@testable import RenderKit

@Suite struct TemporalJitterTests {
    @Test func haltonSequenceIsTheRadicalInverse() {
        #expect(Renderer.halton(1, base: 2) == 0.5)
        #expect(Renderer.halton(2, base: 2) == 0.25)
        #expect(Renderer.halton(3, base: 2) == 0.75)
        #expect(abs(Renderer.halton(1, base: 3) - 1.0 / 3) < 1e-6)
        #expect(abs(Renderer.halton(5, base: 3) - 7.0 / 9) < 1e-6)
    }

    @Test func jitterCoversThePixelEvenly() {
        // Over one cycle every quadrant of the pixel gets a quarter of the samples (within one).
        var quadrants = [0, 0, 0, 0]
        for i in 1...Renderer.jitterPhases {
            let x = Renderer.halton(i, base: 2), y = Renderer.halton(i, base: 3)
            #expect(x > 0 && x < 1 && y > 0 && y < 1)
            quadrants[(x < 0.5 ? 0 : 1) + (y < 0.5 ? 0 : 2)] += 1
        }
        for count in quadrants { #expect(abs(count - Renderer.jitterPhases / 4) <= 1) }
    }
}
