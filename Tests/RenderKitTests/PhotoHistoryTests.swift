import simd
import Testing
@testable import RenderKit

struct PhotoHistoryTests {
    @Test func keepsRecentFramesAndChoosesTheNearestCapture() throws {
        var history = PhotoHistory<Int, Int>()
        for tick in 0...260 {
            let time = Double(tick) / 20
            #expect(history.shouldRecord(at: time))
            let frame = FrameData(camera: RTSCamera(), time: Float(time), backdropSeed: 0)
            history.record(frame, subjects: [tick], trace: 0, at: time)
            #expect(!history.shouldRecord(at: time + 0.01))
        }
        #expect(history.availableDuration == 10)
        #expect(history.snapshot(secondsAgo: 30)?.subjects == [60])
        #expect(history.snapshot(secondsAgo: 5.12)?.subjects == [158])
        #expect(history.snapshot(secondsAgo: 0)?.subjects == [260])
    }

    @Test func capturesEffectsAndVisibilityWithoutTacticalMarkers() throws {
        var frame = FrameData(camera: RTSCamera(), time: 4, backdropSeed: 0)
        let ship = ShipInstance(model: matrix_identity_float4x4, color: SIMD4(1, 1, 1, 0.5), accent: .zero)
        let ring = DecalInstance(kind: .ring, center: .zero, radius: 3, color: SIMD4(repeating: 1))
        let marker = DecalInstance(kind: .ring, center: .zero, radius: 4, color: SIMD4(repeating: 1), tactical: true)
        frame.ships = [ShipDraw(mesh: 0, instance: ship), ShipDraw(mesh: 1, instance: ship, tactical: true)]
        frame.underlays = [marker]
        frame.overlays = [ring, marker]
        frame.beams = [
            BeamInstance(from: .zero, to: SIMD3(0, 1, 0), width: 1, color: .one, intensity: 1),
            BeamInstance(from: .zero, to: SIMD3(0, 1, 0), width: 1, color: .one, intensity: 1, tactical: true),
        ]
        frame.sprites = [.glow(.zero, size: 4, color: .one, intensity: 1),
                         .ionWake(.zero, size: 8, age: 0.4, seed: 3, color: .one, opacity: 0.4)]
        frame.hazards = [HazardVolume(start: .zero, end: SIMD2(50, 30), radius: 25, color: .one)]
        let impact = SIMD3<Float>(4, 5, 6)
        frame.addCombatLight(at: impact, range: 12, color: SIMD3(1, 0.5, 0.2), strength: 1.5)
        frame.addCombatLight(at: impact, range: 12, color: .one, strength: 0)
        frame.hud = [.bar(.zero, width: 2, height: 1, fill: 0.5, color: .one)]
        frame.fog = FogOverlay(cells: [255, 0], width: 2, height: 1, origin: .zero, size: SIMD2(2, 1))

        var history = PhotoHistory<Int, Int>()
        history.record(frame, subjects: [3], trace: 0, at: 4)
        let captured = try #require(history.snapshot(secondsAgo: 0)?.frame)
        #expect(captured.time == 4)
        #expect(captured.ships.map(\.mesh) == [0])
        #expect(captured.ships.first?.instance.color.w == 0)
        #expect(captured.underlays.isEmpty)
        #expect(captured.overlays.first?.center.w == 3)
        #expect(captured.overlays.count == 1)
        #expect(captured.beams.count == 1)
        #expect(captured.sprites.map(\.kind) == [.glow, .ionWake])
        #expect(captured.hazards.first?.startAndRadius.w == 25)
        let light = try #require(captured.combatLights.first)
        #expect(captured.combatLights.count == 1)
        #expect(light.position == impact)
        #expect(light.range == 12)
        #expect(abs(light.colorAndIntensity.w * (15.0 / 16.0) / 36 - 1.5) < 0.0001)
        #expect(captured.hud.isEmpty)
        #expect(captured.fog?.cells == [255, 0])
        #expect(frame.ships.first?.instance.color.w == 0.5)
        #expect(frame.hud.count == 1)
    }

    @Test func evictsOldFramesUnderMemoryPressureAndReplacesTheLiveMoment() {
        var history = PhotoHistory<Int, Int>(byteLimit: 1)
        let frame = FrameData(camera: RTSCamera(), time: 1, backdropSeed: 0)
        history.record(frame, subjects: [0], trace: 0, at: 0)
        history.record(frame, subjects: [1], trace: 0, at: 1)
        history.record(frame, subjects: [2], trace: 0, at: 1)
        #expect(history.availableDuration == 0)
        #expect(history.snapshot(secondsAgo: 10)?.subjects == [2])
        #expect(history.clip(from: 1, to: 0).isEmpty)
    }

    @Test func samplesTheMarkedIntervalInPlaybackOrder() {
        var history = PhotoHistory<Int, Int>()
        for (index, time) in [0.0, 0.12, 0.23, 0.29, 0.43, 0.57].enumerated() {
            let frame = FrameData(camera: RTSCamera(), time: Float(time), backdropSeed: 0)
            history.record(frame, subjects: [index], trace: 0, at: time)
        }
        let clip = history.clip(from: 0.57 - 0.12, to: 0.57 - 0.43)
        #expect(clip.flatMap(\.subjects) == [1, 1, 2, 3, 3, 4])
        #expect(history.clip(from: 0.2, to: 0).isEmpty)
        #expect(history.clip(from: 0.3, to: 0.5).isEmpty)
        #expect(history.clip(from: 0.6, to: 0).isEmpty)
    }

    @Test func keepsTheEffectLayerSeparableThroughCleaning() throws {
        var frame = FrameData(camera: RTSCamera(), time: 2, backdropSeed: 0)
        let base = BeamInstance(from: .zero, to: SIMD3(0, 1, 0), width: 1, color: .one, intensity: 1)
        let marker = BeamInstance(from: .zero, to: SIMD3(0, 2, 0), width: 1, color: .one, intensity: 1, tactical: true)
        frame.beams = [base, marker]
        frame.sprites = [.glow(.zero, size: 1, color: .one, intensity: 1)]
        var layer = FrameData(camera: RTSCamera(), time: 2, backdropSeed: 0)
        layer.beams = [BeamInstance(from: .zero, to: SIMD3(0, 3, 0), width: 2, color: .one, intensity: 1)]
        layer.sprites = [.glow(.one, size: 2, color: .one, intensity: 1), .glow(.one, size: 3, color: .one, intensity: 1)]
        layer.addCombatLight(at: .one, range: 10, color: .one, strength: 1)
        layer.particleStep = 0.05
        frame.appendEffectLayer(layer)
        #expect(frame.effectLayer == EffectLayerCounts(beams: 1, sprites: 2, combatLights: 1))

        var history = PhotoHistory<Int, Int>()
        history.record(frame, subjects: [], trace: 0, at: 2)
        let captured = try #require(history.snapshot(secondsAgo: 0)?.frame)
        #expect(captured.beams.count == 2)
        #expect(captured.effectLayer.beams == 1)

        var rebuilt = FrameData(camera: RTSCamera(), time: 2, backdropSeed: 0)
        rebuilt.sprites = [.glow(.zero, size: 9, color: .one, intensity: 1)]
        rebuilt.particleBursts = [ParticleBurst(.spark, count: 3, at: .zero, direction: SIMD3(0, 1, 0), spread: 1,
                                                speed: 1, life: 1, hot: .one, intensity: 1, width: 1, seed: 1)]
        let swapped = captured.replacingEffectLayer(with: rebuilt)
        #expect(swapped.beams.map(\.end.y) == [1])
        #expect(swapped.sprites.map(\.position.w) == [1, 9])
        #expect(swapped.combatLights.isEmpty)
        #expect(swapped.particleBursts.count == 1)
        #expect(swapped.effectLayer == EffectLayerCounts(sprites: 1))
    }

    @Test func countsTracesAgainstTheMemoryBudget() {
        let frame = FrameData(camera: RTSCamera(), time: 0, backdropSeed: 0)
        var history = PhotoHistory<Int, Int>(byteLimit: 64 * 1024)
        for tick in 0..<200 {
            history.record(frame, subjects: [], trace: tick, traceBytes: 4096, at: Double(tick) / 20)
            #expect(history.storedBytes <= 64 * 1024)
        }
        #expect(history.count < 16)
        #expect(history.snapshot(secondsAgo: 0)?.trace == 199)
    }

    @Test func leadsIntoAMomentOldestFirst() throws {
        var history = PhotoHistory<Int, Int>()
        for tick in 0...100 {
            let frame = FrameData(camera: RTSCamera(), time: Float(tick) / 20, backdropSeed: 0)
            history.record(frame, subjects: [], trace: tick, at: Double(tick) / 20)
        }
        let moment = try #require(history.snapshot(secondsAgo: 1))
        #expect(history.lead(into: moment, seconds: 2).map(\.trace) == Array(40...80))
    }
}
