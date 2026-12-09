import simd

/// Trauma-driven camera shake: events add trauma (0–1), which decays linearly, and the camera shakes by trauma²
/// through smooth noise, so small knocks barely register and big ones land hard. Apply it to the copy of the camera
/// sent for rendering only, never to the camera used for picking.
public struct CameraShake: Sendable {
    public private(set) var trauma: Float = 0

    /// Trauma lost per second.
    public static let decay: Float = 1.2
    /// Shake at full trauma: yaw and pitch (radians) and focus slide (fraction of camera distance).
    public static let maxYaw: Float = 0.016
    public static let maxPitch: Float = 0.011
    public static let maxSlide: Float = 0.006
    /// Noise frequency, Hz.
    public static let frequency: Float = 16

    public init() {}

    public var intensity: Float { trauma * trauma }

    public mutating func add(_ amount: Float) { trauma = min(1, trauma + max(0, amount)) }

    public mutating func update(dt: Float) { trauma = max(0, trauma - Self.decay * dt) }

    public mutating func reset() { trauma = 0 }

    /// How much of an event's trauma reaches a camera `distance` away: full up close, about a third at the default
    /// tactical distance, under a tenth at strategic zoom.
    public static func falloff(distance: Float) -> Float {
        let d = distance / 350
        return 1 / (1 + d * d)
    }

    /// `camera` shaken at `time` (seconds). Unchanged with no trauma.
    public func apply(to camera: RTSCamera, time: Float) -> RTSCamera {
        let s = intensity
        guard s > 0 else { return camera }
        let t = time * Self.frequency
        var shaken = camera
        shaken.yaw += Self.maxYaw * s * Self.noise(t, seed: 0)
        shaken.pitch += Self.maxPitch * s * Self.noise(t, seed: 1)
        shaken.focus += SIMD2(Self.noise(t, seed: 2), Self.noise(t, seed: 3)) * (Self.maxSlide * s * camera.distance)
        return shaken
    }

    /// Smooth value noise in -1…1: a random value at each integer, eased between.
    static func noise(_ t: Float, seed: Float) -> Float {
        func hash(_ i: Float) -> Float {
            let h = sin(i * 127.1 + seed * 311.7) * 43758.5453
            return (h - h.rounded(.down)) * 2 - 1
        }
        let i = t.rounded(.down)
        let f = t - i
        let u = f * f * (3 - 2 * f)
        return hash(i) + (hash(i + 1) - hash(i)) * u
    }
}
