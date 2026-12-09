import simd

// World space: X right, Y up, Z toward the default camera. The sim plane (x, y) maps to
// world (x, altitude, -y) so that sim +y is "up" on screen.

@inlinable
public func worldPosition(_ sim: SIMD2<Float>, altitude: Float = 0) -> SIMD3<Float> {
    SIMD3(sim.x, altitude, -sim.y)
}

@inlinable
public func simPosition(_ world: SIMD3<Float>) -> SIMD2<Float> { SIMD2(world.x, -world.z) }

extension float4x4 {
    /// Right-handed perspective, Metal clip space (z in 0...1).
    public static func perspective(fovY: Float, aspect: Float, near: Float, far: Float) -> float4x4 {
        let y = 1 / tan(fovY * 0.5)
        let x = y / aspect
        let z = far / (near - far)
        return float4x4(columns: (
            SIMD4(x, 0, 0, 0),
            SIMD4(0, y, 0, 0),
            SIMD4(0, 0, z, -1),
            SIMD4(0, 0, z * near, 0)))
    }

    public static func lookAt(eye: SIMD3<Float>, target: SIMD3<Float>, up: SIMD3<Float>) -> float4x4 {
        let f = normalize(target - eye)
        let s = normalize(cross(f, up))
        let u = cross(s, f)
        return float4x4(columns: (
            SIMD4(s.x, u.x, -f.x, 0),
            SIMD4(s.y, u.y, -f.y, 0),
            SIMD4(s.z, u.z, -f.z, 0),
            SIMD4(-dot(s, eye), -dot(u, eye), dot(f, eye), 1)))
    }

    public static func translation(_ t: SIMD3<Float>) -> float4x4 {
        var m = matrix_identity_float4x4
        m.columns.3 = SIMD4(t, 1)
        return m
    }

    /// Rotation about +Y. Positive angle turns +X toward -Z (sim heading convention).
    public static func rotationY(_ a: Float) -> float4x4 {
        let c = cos(a), s = sin(a)
        return float4x4(columns: (
            SIMD4(c, 0, -s, 0),
            SIMD4(0, 1, 0, 0),
            SIMD4(s, 0, c, 0),
            SIMD4(0, 0, 0, 1)))
    }

    public static func rotationX(_ a: Float) -> float4x4 {
        let c = cos(a), s = sin(a)
        return float4x4(columns: (
            SIMD4(1, 0, 0, 0),
            SIMD4(0, c, s, 0),
            SIMD4(0, -s, c, 0),
            SIMD4(0, 0, 0, 1)))
    }

    /// Rotation about +Z: turns +X toward +Y (a hull's nose up).
    public static func rotationZ(_ a: Float) -> float4x4 {
        let c = cos(a), s = sin(a)
        return float4x4(columns: (
            SIMD4(c, s, 0, 0),
            SIMD4(-s, c, 0, 0),
            SIMD4(0, 0, 1, 0),
            SIMD4(0, 0, 0, 1)))
    }

    public static func scale(_ s: Float) -> float4x4 {
        float4x4(diagonal: SIMD4(s, s, s, 1))
    }
}

/// A camera-centered directional shadow volume with a texel-snapped origin in light space.
struct SunShadowProjection {
    let matrix: float4x4
    let worldTexel: Float
    let depthPerTexel: Float

    init(camera: RTSCamera, aspect: Float, towardSun: SIMD3<Float>, resolution: Int) {
        let extent = max(90, min(760, camera.distance * 0.9 * max(1, aspect / 1.6)))
        let halfDepth = extent + 120
        worldTexel = 2 * extent / Float(resolution)
        depthPerTexel = worldTexel / (2 * halfDepth)

        let center = worldPosition(camera.focus)
        let right = normalize(cross(SIMD3<Float>(0, 1, 0), towardSun))
        let up = cross(towardSun, right)
        let snappedX = (dot(right, center) / worldTexel).rounded() * worldTexel
        let snappedY = (dot(up, center) / worldTexel).rounded() * worldTexel
        let x = right / extent, y = up / extent, z = -towardSun / (2 * halfDepth)
        matrix = float4x4(columns: (
            SIMD4(x.x, y.x, z.x, 0),
            SIMD4(x.y, y.y, z.y, 0),
            SIMD4(x.z, y.z, z.z, 0),
            SIMD4(-snappedX / extent, -snappedY / extent, 0.5 - dot(z, center), 1)))
    }
}

/// Linear RGB of a blackbody at `kelvin`, scaled so its brightest channel is 1. A fit to the
/// Planckian locus (Tanner Helland's), converted from sRGB to linear; good from 1000 K to 40000 K.
public func blackbodyColor(kelvin: Float) -> SIMD3<Float> {
    let t = min(max(kelvin, 1000), 40000) / 100
    let r: Float = t <= 66 ? 255 : 329.698727446 * pow(t - 60, -0.1332047592)
    let g: Float = t <= 66 ? 99.4708025861 * log(t) - 161.1195681661 : 288.1221695283 * pow(t - 60, -0.0755148492)
    let b: Float = t >= 66 ? 255 : (t <= 19 ? 0 : 138.5177312231 * log(t - 10) - 305.0447927307)
    func linear(_ c: Float) -> Float {
        let v = min(max(c / 255, 0), 1)
        return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4)
    }
    let rgb = SIMD3(linear(r), linear(g), linear(b))
    return rgb / max(rgb.max(), 1e-6)
}

/// Shortest-path angle interpolation (render-side only; sim uses SimMath).
@inlinable
public func lerpAngle(_ a: Float, _ b: Float, _ t: Float) -> Float {
    var d = (b - a).truncatingRemainder(dividingBy: 2 * .pi)
    if d > .pi { d -= 2 * .pi } else if d < -.pi { d += 2 * .pi }
    return a + d * t
}
