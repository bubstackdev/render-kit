import simd

/// Classic RTS camera: orbits a focus point on the play plane at a fixed pitch.
public struct RTSCamera: Sendable {
    public var focus: SIMD2<Float> = .zero          // sim-plane coordinates
    public var focusAltitude: Float = 0
    public var distance: Float = 520
    public var yaw: Float = 0                        // radians around world Y
    public var pitch: Float = 0.95                   // radians below horizontal
    public var fovY: Float = 0.75
    public var minDistance: Float = 80
    public var maxDistance: Float = 1400
    public var bounds: SIMD2<Float> = SIMD2(2000, 2000) // map size; focus is clamped inside

    public init() {}

    public var eye: SIMD3<Float> {
        let target = worldPosition(focus, altitude: focusAltitude)
        let horizontal = distance * cos(pitch)
        let offset = SIMD3<Float>(horizontal * sin(yaw), distance * sin(pitch), horizontal * cos(yaw))
        return target + offset
    }

    public func viewMatrix() -> float4x4 {
        .lookAt(eye: eye, target: worldPosition(focus, altitude: focusAltitude), up: SIMD3(0, 1, 0))
    }

    public func projectionMatrix(aspect: Float) -> float4x4 {
        .perspective(fovY: fovY, aspect: aspect, near: Self.nearPlane, far: farPlane)
    }

    static let nearPlane: Float = 2
    var farPlane: Float { max(20000, distance * 4) }

    /// Pan in screen-aligned directions, scaled so the speed feels the same at any zoom.
    public mutating func pan(screenDelta: SIMD2<Float>) {
        let right = SIMD2<Float>(cos(yaw), sin(yaw))    // sim-plane vectors for screen right/up
        let up = SIMD2<Float>(-sin(yaw), cos(yaw))
        let scale = distance / 520
        focus += (right * screenDelta.x + up * screenDelta.y) * scale
        clampFocus()
    }

    public mutating func zoom(by factor: Float) {
        distance = min(max(distance * factor, minDistance), maxDistance)
    }

    /// Distance at which the whole battle plane fits within the requested screen margins.
    public func distanceToFitMap(aspect: Float, pitch: Float) -> Float {
        distanceToFitPlane(halfExtents: bounds / 2, aspect: aspect, pitch: pitch)
    }

    /// Fits a rectangle centered on the camera focus, with coverage measured in normalized screen coordinates.
    public func distanceToFitPlane(halfExtents: SIMD2<Float>, aspect: Float, pitch: Float, coverage: Float = 0.84) -> Float {
        let halfHeight = tan(fovY * 0.5) * coverage
        let halfWidth = halfHeight * max(aspect, 0.01)
        let right = SIMD2<Float>(cos(yaw), sin(yaw))
        let north = SIMD2<Float>(-right.y, right.x)
        var needed = minDistance
        for x in [-halfExtents.x, halfExtents.x] {
            for y in [-halfExtents.y, halfExtents.y] {
                let corner = SIMD2(x, y)
                let along = dot(corner, north)
                let depth = -along * cos(pitch)
                let span = max(abs(dot(corner, right)) / halfWidth, abs(along * sin(pitch)) / halfHeight)
                needed = max(needed, depth + span)
            }
        }
        return needed
    }

    public mutating func clampFocus() {
        let half = bounds / 2
        focus = simd_clamp(focus, -half, half)
    }

    /// Ray from the camera through a point in normalized device coordinates (x, y in -1...1).
    public func ray(ndc: SIMD2<Float>, aspect: Float) -> (origin: SIMD3<Float>, direction: SIMD3<Float>) {
        let inv = (projectionMatrix(aspect: aspect) * viewMatrix()).inverse
        let near = inv * SIMD4(ndc.x, ndc.y, 0, 1)
        let far = inv * SIMD4(ndc.x, ndc.y, 1, 1)
        let a = SIMD3(near.x, near.y, near.z) / near.w
        let b = SIMD3(far.x, far.y, far.z) / far.w
        return (a, normalize(b - a))
    }

    /// Where an NDC point hits the play plane (world y = 0), in sim coordinates.
    public func planePoint(ndc: SIMD2<Float>, aspect: Float) -> SIMD2<Float>? {
        let (o, d) = ray(ndc: ndc, aspect: aspect)
        guard abs(d.y) > 1e-5 else { return nil }
        let t = -o.y / d.y
        guard t > 0 else { return nil }
        return simPosition(o + d * t)
    }

    /// Projects a world point to NDC; nil if behind the camera.
    public func project(_ world: SIMD3<Float>, aspect: Float) -> SIMD2<Float>? {
        let clip = projectionMatrix(aspect: aspect) * viewMatrix() * SIMD4(world, 1)
        guard clip.w > 0 else { return nil }
        return SIMD2(clip.x, clip.y) / clip.w
    }
}

/// The low "cinematic" framing (#153): 10–20° of pitch instead of gameplay's 54°, turned toward the key light so
/// the horizon, the star and the lower sky frame a backlit subject. Used for fleet arrivals and to open photo mode.
public enum CinematicFraming {
    public static let pitchRange: ClosedRange<Float> = 0.17...0.35
    public static let fovY: Float = 1.05  // 60°: a little wider than gameplay, so a star up to ~19° stays in frame
    /// How far the star sits off frame centre (radians), putting it on a third rather than behind the subject.
    public static let starOffset: Float = 0.32

    /// `camera` reframed around `focus` from `distance`, looking toward `light` (the direction toward the star).
    /// `side` (+1 or -1) puts the star right or left of the subject.
    public static func frame(_ camera: RTSCamera, focus: SIMD2<Float>, altitude: Float = 0, distance: Float,
                             towardLight light: SIMD3<Float>, side: Float = 1) -> RTSCamera {
        var framed = camera
        framed.focus = focus
        framed.focusAltitude = altitude
        framed.fovY = fovY
        framed.distance = min(max(distance, framed.minDistance), framed.maxDistance)
        let level = SIMD2(light.x, light.z)
        let reach = simd_length(level)
        let elevation = atan2(light.y, max(reach, 1e-4))
        // Pitch low enough to bring the star into the top of frame when it's low in the sky; never under 10°.
        framed.pitch = min(max(elevation - fovY * 0.5 * 0.8, pitchRange.lowerBound), pitchRange.upperBound)
        // The camera looks along -(sin yaw, cos yaw) on the plane: point that at the star's bearing, then offset.
        let bearing = reach > 1e-4 ? atan2(-level.x, -level.y) : camera.yaw
        framed.yaw = bearing + (side < 0 ? -starOffset : starOffset)
        return framed
    }
}

/// Gameplay zoom preserves the point under the pointer, then levels and centers the whole map at its limit.
public struct StrategicZoom {
    public static let overviewPitch: Float = 1.52
    public private(set) var closePitch: Float

    public init(closePitch: Float = 0.95) { self.closePitch = closePitch }

    public func fit(_ camera: RTSCamera, aspect: Float) -> Float {
        max(camera.minDistance, camera.distanceToFitMap(aspect: aspect, pitch: Self.overviewPitch))
    }

    private func start(_ limit: Float) -> Float { min(820, limit * 0.52) }

    public func iconBlend(at distance: Float, limit: Float) -> Float {
        smooth(distance, from: start(limit), to: min(1450, limit))
    }

    private func smooth(_ value: Float, from start: Float, to end: Float) -> Float {
        let t = min(1, max(0, (value - start) / max(1, end - start)))
        return t * t * (3 - 2 * t)
    }

    public mutating func zoom(_ camera: inout RTSCamera, factor: Float, anchor: SIMD2<Float>, aspect: Float) {
        guard factor.isFinite, factor > 0 else { return }
        let limit = fit(camera, aspect: aspect)
        let distance = camera.distance
        if distance <= start(limit) { closePitch = camera.pitch }
        let pinned = camera.planePoint(ndc: anchor, aspect: aspect)
        camera.maxDistance = limit
        camera.zoom(by: factor)
        let pitchBlend = smooth(camera.distance, from: start(limit), to: limit * 0.94)
        camera.pitch = closePitch + (Self.overviewPitch - closePitch) * pitchBlend
        if let pinned, let shifted = camera.planePoint(ndc: anchor, aspect: aspect) {
            camera.focus += pinned - shifted
        }
        let previousCentering = smooth(distance, from: limit * 0.74, to: limit)
        let centering = smooth(camera.distance, from: limit * 0.74, to: limit)
        if centering > previousCentering {
            camera.focus *= (1 - centering) / max(0.001, 1 - previousCentering)
        }
        if camera.distance >= limit {
            camera.focus = .zero
            camera.focusAltitude = 0
        }
        camera.clampFocus()
    }
}
