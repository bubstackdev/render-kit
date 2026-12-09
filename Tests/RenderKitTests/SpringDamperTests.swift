import Testing
@testable import RenderKit

@Suite struct SpringDamperTests {
    /// Runs a spring at the game's lean settings (20 ticks/s, 4 sub-steps) for `seconds`, recording each tick.
    private func run(omega: Float, from start: Float = 0, target: Float, seconds: Float) -> [Float] {
        var spring = SpringDamper(value: start)
        var trace: [Float] = []
        for _ in 0..<Int(seconds * 20) {
            for _ in 0..<4 { spring.step(toward: target, omega: omega, damping: 0.5, dt: 1.0 / 80) }
            trace.append(spring.value)
        }
        return trace
    }

    @Test func turnEndEasesOutOverseveralTicksInsteadOfSnapping() {
        // A hull leaning 0.4 rad when its turn ends: the first tick keeps most of the lean.
        let trace = run(omega: 6, from: 0.4, target: 0, seconds: 3)
        #expect(trace[0] > 0.3)
        #expect(zip(trace, trace.dropFirst()).allSatisfy { abs($0 - $1) < 0.12 })
        #expect(abs(trace.last!) < 0.005)
    }

    @Test func leanOvershootsThenSettles() {
        let trace = run(omega: 6, target: 0.4, seconds: 3)
        #expect(trace.max()! > 0.42)  // a visible overshoot (about 16% at this damping)
        #expect(trace.max()! < 0.5)
        #expect(abs(trace.last! - 0.4) < 0.005)
    }

    @Test func capitalsLeanSlowerThanFighters() {
        let fighter = run(omega: 6, target: 0.4, seconds: 0.5).last!
        let capital = run(omega: 1.2, target: 0.4, seconds: 0.5).last!
        #expect(fighter > 0.35)
        #expect(capital < 0.15)
    }

    @Test func stableAtTheStiffestSetting() {
        let trace = run(omega: 8, target: 1, seconds: 10)
        #expect(trace.allSatisfy { $0.isFinite && abs($0) < 1.5 })
    }
}
