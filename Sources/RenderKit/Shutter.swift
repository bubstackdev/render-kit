import simd

extension FrameData {
    /// A presentation sample between two recorded render frames. Hulls pair by stable identity. Effects without
    /// an identity interpolate only when their kind, seed and nearby endpoints agree; births and cuts stay discrete.
    public static func shutterSample(from a: FrameData, to b: FrameData, fraction t: Float, camera: RTSCamera) -> FrameData {
        let later = t >= 0.5
        var frame = later ? b : a
        frame.camera = camera
        frame.time = a.time + t * (b.time - a.time)
        guard t > 0, t < 1 else { return frame }

        func shipsByID(_ ships: [ShipDraw]) -> [UInt64: ShipDraw] {
            Dictionary(ships.compactMap { ship in ship.motionID.map { ($0, ship) } }, uniquingKeysWith: { first, _ in first })
        }
        let other = shipsByID(later ? a.ships : b.ships)
        for index in frame.ships.indices {
            let ship = frame.ships[index]
            guard let id = ship.motionID, let match = other[id], match.mesh == ship.mesh else { continue }
            let first = later ? match.instance.model : ship.instance.model
            let last = later ? ship.instance.model : match.instance.model
            if let model = shutterTransform(first, last, t) { frame.ships[index].instance.model = model }
        }
        for i in 0..<min(a.beams.count, b.beams.count) {
            let x = a.beams[i], y = b.beams[i]
            guard x.appearance == y.appearance, x.color == y.color, x.start.w.sign == y.start.w.sign,
                  shutterNearby(x.start, y.start), shutterNearby(x.end, y.end) else { continue }
            frame.beams[i].start = simd_mix(x.start, y.start, SIMD4(repeating: t))
            frame.beams[i].end = simd_mix(x.end, y.end, SIMD4(repeating: t))
        }
        for i in 0..<min(a.sprites.count, b.sprites.count) {
            let x = a.sprites[i], y = b.sprites[i]
            guard x.kind == y.kind, x.params.z == y.params.z, shutterNearby(x.position, y.position) else { continue }
            frame.sprites[i].position = simd_mix(x.position, y.position, SIMD4(repeating: t))
            frame.sprites[i].color = simd_mix(x.color, y.color, SIMD4(repeating: t))
            frame.sprites[i].params.y = x.params.y + t * (y.params.y - x.params.y)
        }
        for i in 0..<min(a.shields.count, b.shields.count) {
            let x = a.shields[i], y = b.shields[i]
            guard x.style == y.style, dot(x.impact, y.impact) > 0.9,
                  let model = shutterTransform(x.model, y.model, t) else { continue }
            frame.shields[i].model = model
            frame.shields[i].color = simd_mix(x.color, y.color, SIMD4(repeating: t))
            frame.shields[i].appearance.y = x.appearance.y + t * (y.appearance.y - x.appearance.y)
        }
        for i in 0..<min(a.combatLights.count, b.combatLights.count) {
            let x = a.combatLights[i], y = b.combatLights[i]
            let c = x.colorAndIntensity - y.colorAndIntensity
            guard abs(c.x) + abs(c.y) + abs(c.z) < 0.02, shutterNearby(x.positionAndRange, y.positionAndRange) else { continue }
            frame.combatLights[i].positionAndRange = simd_mix(x.positionAndRange, y.positionAndRange, SIMD4(repeating: t))
            frame.combatLights[i].colorAndIntensity = simd_mix(x.colorAndIntensity, y.colorAndIntensity, SIMD4(repeating: t))
        }
        return frame
    }
}

private func shutterNearby(_ a: SIMD4<Float>, _ b: SIMD4<Float>) -> Bool {
    let d = a - b
    return d.x * d.x + d.y * d.y + d.z * d.z < 64 * 64
}

private func shutterTransform(_ a: float4x4, _ b: float4x4, _ t: Float) -> float4x4? {
    guard shutterNearby(a.columns.3, b.columns.3) else { return nil }
    func basis(_ model: float4x4) -> (float3x3, SIMD3<Float>)? {
        let x = SIMD3(model.columns.0.x, model.columns.0.y, model.columns.0.z)
        let y = SIMD3(model.columns.1.x, model.columns.1.y, model.columns.1.z)
        let z = SIMD3(model.columns.2.x, model.columns.2.y, model.columns.2.z)
        let scale = SIMD3(length(x), length(y), length(z))
        guard scale.min() > 1e-5, dot(cross(x, y), z) > 0 else { return nil }
        return (float3x3(x / scale.x, y / scale.y, z / scale.z), scale)
    }
    guard let (ra, sa) = basis(a), let (rb, sb) = basis(b) else { return nil }
    let r = float3x3(simd_slerp(simd_quatf(ra), simd_quatf(rb), t))
    let s = simd_mix(sa, sb, SIMD3(repeating: t))
    return float4x4(SIMD4(r.columns.0 * s.x, 0), SIMD4(r.columns.1 * s.y, 0), SIMD4(r.columns.2 * s.z, 0),
                    simd_mix(a.columns.3, b.columns.3, SIMD4(repeating: t)))
}
