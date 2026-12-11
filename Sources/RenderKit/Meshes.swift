import Metal
import MetalKit
import simd

/// GPU vertex (64 bytes, mirrored in Main.metal).
public struct MeshVertex {
    /// xyz, w = faction-accent mask (0...1): painted in the owner's colour.
    public var position: SIMD4<Float>
    /// xyz, w = emissive strength. Negative strength animates a material-colored pulse.
    public var normal: SIMD4<Float>
    /// Linear base colour rgb, w = roughness.
    public var color: SIMD4<Float>
    /// uv.xy, z = metallic, w = ambient occlusion.
    public var extra: SIMD4<Float>

    public init(position: SIMD4<Float>, normal: SIMD4<Float>,
                color: SIMD4<Float> = SIMD4(0.55, 0.57, 0.6, 0.45), extra: SIMD4<Float> = SIMD4(0, 0, 0.7, 1)) {
        self.position = position
        self.normal = normal
        self.color = color
        self.extra = extra
    }
}

/// A PBR surface description for procedural meshes.
public struct SurfaceMaterial: Sendable {
    public var baseColor: SIMD3<Float>
    public var roughness: Float
    public var metallic: Float

    public static let hull = SurfaceMaterial(baseColor: SIMD3(0.56, 0.58, 0.62), roughness: 0.42, metallic: 0.75)
    public static let darkHull = SurfaceMaterial(baseColor: SIMD3(0.22, 0.23, 0.26), roughness: 0.55, metallic: 0.6)
    public static let rock = SurfaceMaterial(baseColor: SIMD3(0.42, 0.33, 0.24), roughness: 0.9, metallic: 0.05)
    public static let plain = SurfaceMaterial(baseColor: SIMD3(1, 1, 1), roughness: 0.5, metallic: 0)
}

/// A draw range within a mesh that shares its surface textures.
public struct MeshPart {
    public let start: Int
    public let count: Int
    public let texture: MTLTexture?
    public let normalTexture: MTLTexture?
    public let normalScale: Float
    public var metallicRoughnessTexture: MTLTexture? = nil
    public var occlusionTexture: MTLTexture? = nil
    public var occlusionStrength: Float = 0
    public var emissiveTexture: MTLTexture? = nil
}

extension MeshVertex {
    /// The emissive value in `normal.w`: intensity, negative for an `armadaEmissivePulse` emitter, and offset by
    /// `teamOffset` when it glows in the owner's faction accent rather than its own colour.
    static let teamOffset: Float = 16
    static func emissiveCode(_ intensity: Float, pulse: Bool, team: Bool) -> Float {
        guard intensity > 0 else { return 0 }
        let magnitude = min(intensity, teamOffset / 2 - 0.01) + (team ? teamOffset : 0)
        return pulse ? -magnitude : magnitude
    }
}

/// An engine outlet in the same model coordinates as the rendered vertices.
public struct EngineOutlet {
    public let position: SIMD3<Float>
    public let radius: Float
    public var direction: SIMD3<Float> = SIMD3(-1, 0, 0)
}

public struct BreakupPiece {
    public let mesh: Int32
    public let pivot: SIMD3<Float>
}

public struct GPUMesh {
    public let vertexBuffer: MTLBuffer
    public let vertexCount: Int
    /// Distance from the origin to the farthest vertex (for culling and picking hints).
    public let boundingRadius: Float
    public let halfExtents: SIMD3<Float>
    public let parts: [MeshPart]
    public let engineOutlets: [EngineOutlet]
    public let hardpoints: [ModelHardpoint]
    let pointLights: [ModelPointLight]
    let rockDetail: Bool

    /// Finds the nearest surface on a model-space ray using the shared vertex buffer.
    public func hullSurface(from origin: SIMD3<Float>, toward direction: SIMD3<Float>)
        -> (position: SIMD3<Float>, normal: SIMD3<Float>)? {
        let vertices = vertexBuffer.contents().assumingMemoryBound(to: MeshVertex.self)
        var closest: Float = .infinity
        var surfaceNormal = SIMD3<Float>.zero
        for i in stride(from: 0, to: vertexCount - 2, by: 3) {
            let a = vertices[i].position
            let b = vertices[i + 1].position - a
            let c = vertices[i + 2].position - a
            let edge1 = SIMD3(b.x, b.y, b.z), edge2 = SIMD3(c.x, c.y, c.z)
            let p = cross(direction, edge2)
            let determinant = dot(edge1, p)
            guard abs(determinant) > 1e-8 else { continue }
            let delta = origin - SIMD3(a.x, a.y, a.z)
            let u = dot(delta, p) / determinant
            guard u >= 0, u <= 1 else { continue }
            let q = cross(delta, edge1)
            let v = dot(direction, q) / determinant
            guard v >= 0, u + v <= 1 else { continue }
            let depth = dot(edge2, q) / determinant
            guard depth > 0, depth < closest else { continue }
            closest = depth
            let normal = normalize(cross(edge1, edge2))
            surfaceNormal = dot(normal, direction) < 0 ? normal : -normal
        }
        guard closest.isFinite else { return nil }
        return (origin + direction * closest, surfaceNormal)
    }
}

/// Builds placeholder meshes out of simple primitives. Ships face +X with +Y up and fit in
/// roughly a unit sphere; the renderer scales them by the ship's radius.
struct MeshBuilder {
    var vertices: [MeshVertex] = []
    /// Applied to everything added afterwards.
    var material = SurfaceMaterial.hull

    /// Procedural hulls' emitters (drives, windows) glow in the owner's faction accent.
    func vertex(_ p: SIMD3<Float>, _ n: SIMD3<Float>, accent: Float, emissive: Float) -> MeshVertex {
        MeshVertex(position: SIMD4(p, accent),
                   normal: SIMD4(n, MeshVertex.emissiveCode(abs(emissive), pulse: emissive < 0, team: true)),
                   color: SIMD4(material.baseColor, material.roughness),
                   extra: SIMD4(0, 0, material.metallic, 1))
    }

    mutating func triangle(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>,
                           accent: Float = 0, emissive: Float = 0) {
        let n = normalize(cross(b - a, c - a))
        guard n.x.isFinite else { return }
        for p in [a, b, c] {
            vertices.append(vertex(p, n, accent: accent, emissive: emissive))
        }
    }

    mutating func quad(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ d: SIMD3<Float>,
                       accent: Float = 0, emissive: Float = 0) {
        triangle(a, b, c, accent: accent, emissive: emissive)
        triangle(a, c, d, accent: accent, emissive: emissive)
    }

    /// Smooth-shaded ellipsoid.
    mutating func ellipsoid(center: SIMD3<Float>, radii: SIMD3<Float>, slices: Int = 24, stacks: Int = 12,
                            accent: Float = 0, emissive: Float = 0) {
        func point(_ i: Int, _ j: Int) -> (SIMD3<Float>, SIMD3<Float>) {
            let theta = Float(i) / Float(slices) * 2 * .pi
            let phi = Float(j) / Float(stacks) * .pi
            let unit = SIMD3<Float>(cos(phi), sin(phi) * cos(theta), sin(phi) * sin(theta))
            let p = center + unit * radii
            let n = normalize(unit / radii)
            return (p, n)
        }
        for i in 0..<slices {
            for j in 0..<stacks {
                let quad = [point(i, j), point(i + 1, j), point(i + 1, j + 1), point(i, j + 1)]
                for k in [0, 2, 1, 0, 3, 2] { // counter-clockwise seen from outside
                    let (p, n) = quad[k]
                    vertices.append(vertex(p, n, accent: accent, emissive: emissive))
                }
            }
        }
    }

    /// Axis-aligned box.
    mutating func box(center: SIMD3<Float>, half h: SIMD3<Float>, accent: Float = 0, emissive: Float = 0) {
        let c = center
        cuboid({ (x: Float, y: Float, z: Float) in c + SIMD3(x * h.x, y * h.y, z * h.z) }, accent: accent, emissive: emissive)
    }

    /// Box stretched from `a` to `c` in any direction; `half` is its (width, height) half-extent.
    /// Height runs towards +Y where it can (along +X for a vertical beam).
    mutating func beam(from a: SIMD3<Float>, to c: SIMD3<Float>, half: SIMD2<Float>, accent: Float = 0, emissive: Float = 0) {
        let d = c - a, len = length(d)
        guard len > 1e-5 else { return }
        let fwd = d / len
        let ref: SIMD3<Float> = abs(fwd.y) > 0.95 ? SIMD3(1, 0, 0) : SIMD3(0, 1, 0)
        let side = normalize(cross(fwd, ref)), up = cross(side, fwd) // (fwd, up, side) is right-handed
        let mid = (a + c) / 2, hl = len / 2
        cuboid({ (x: Float, y: Float, z: Float) in mid + fwd * (x * hl) + up * (y * half.y) + side * (z * half.x) },
               accent: accent, emissive: emissive)
    }

    /// Lit windows: `count` small outward-facing panels evenly spaced around a vertical circle at
    /// height `y`; `fill` is the fraction of the circumference they cover.
    mutating func windowRing(center: SIMD2<Float> = .zero, radius r: Float, y: Float, count: Int,
                             height h: Float = 0.014, fill: Float = 0.45, emissive: Float = 1, phase: Float = 0) {
        let half = fill / Float(count) * .pi
        func p(_ a: Float, _ y: Float) -> SIMD3<Float> { SIMD3(center.x + cos(a) * r, y, center.y + sin(a) * r) }
        for i in 0..<count {
            let a = (Float(i) + phase) / Float(count) * 2 * .pi
            quad(p(a - half, y - h), p(a - half, y + h), p(a + half, y + h), p(a + half, y - h), emissive: emissive)
        }
    }

    /// Six faces of the unit cube [-1, 1]³ mapped through `p` (which must preserve handedness).
    private mutating func cuboid(_ p: (Float, Float, Float) -> SIMD3<Float>, accent: Float, emissive: Float) {
        let faces: [[SIMD3<Float>]] = [
            [p(1, -1, -1), p(1, 1, -1), p(1, 1, 1), p(1, -1, 1)],
            [p(-1, -1, 1), p(-1, 1, 1), p(-1, 1, -1), p(-1, -1, -1)],
            [p(-1, 1, -1), p(-1, 1, 1), p(1, 1, 1), p(1, 1, -1)],
            [p(-1, -1, 1), p(-1, -1, -1), p(1, -1, -1), p(1, -1, 1)],
            [p(-1, -1, 1), p(1, -1, 1), p(1, 1, 1), p(-1, 1, 1)],
            [p(1, -1, -1), p(-1, -1, -1), p(-1, 1, -1), p(1, 1, -1)],
        ]
        for f in faces { quad(f[0], f[1], f[2], f[3], accent: accent, emissive: emissive) }
    }

    /// Cylinder along X.
    mutating func cylinderX(from x0: Float, to x1: Float, center: SIMD2<Float>, radius: SIMD2<Float>,
                            segments: Int = 16, accent: Float = 0, emissive: Float = 0, capEmissive: Float? = nil) {
        for i in 0..<segments {
            let a0 = Float(i) / Float(segments) * 2 * .pi
            let a1 = Float(i + 1) / Float(segments) * 2 * .pi
            func ring(_ x: Float, _ a: Float) -> SIMD3<Float> {
                SIMD3(x, center.x + cos(a) * radius.x, center.y + sin(a) * radius.y)
            }
            quad(ring(x0, a0), ring(x0, a1), ring(x1, a1), ring(x1, a0), accent: accent, emissive: emissive)
            let mid0 = SIMD3(x0, center.x, center.y), mid1 = SIMD3(x1, center.x, center.y)
            triangle(mid0, ring(x0, a1), ring(x0, a0), accent: accent, emissive: capEmissive ?? emissive)
            triangle(mid1, ring(x1, a0), ring(x1, a1), accent: accent, emissive: emissive)
        }
    }

    /// Vertical cylinder (axis = Y) with caps.
    mutating func cylinderY(center: SIMD2<Float>, radius: Float, from y0: Float, to y1: Float,
                            segments: Int = 20, accent: Float = 0, emissive: Float = 0, topAccent: Float? = nil) {
        annulusY(center: center, inner: 0, outer: radius, from: y0, to: y1, segments: segments,
                 accent: accent, emissive: emissive, topAccent: topAccent)
    }

    /// Flat ring (washer) around the Y axis; `inner` 0 makes a solid disc/cylinder.
    mutating func annulusY(center: SIMD2<Float> = .zero, inner: Float, outer: Float, from y0: Float, to y1: Float,
                           segments: Int = 32, accent: Float = 0, emissive: Float = 0,
                           topAccent: Float? = nil, outerEmissive: Float? = nil) {
        func p(_ r: Float, _ a: Float, _ y: Float) -> SIMD3<Float> {
            SIMD3(center.x + cos(a) * r, y, center.y + sin(a) * r)
        }
        for i in 0..<segments {
            let a0 = Float(i) / Float(segments) * 2 * .pi
            let a1 = Float(i + 1) / Float(segments) * 2 * .pi
            // Outer wall, top, bottom (+ inner wall when hollow).
            quad(p(outer, a0, y0), p(outer, a0, y1), p(outer, a1, y1), p(outer, a1, y0),
                 accent: accent, emissive: outerEmissive ?? emissive)
            if inner > 0 {
                quad(p(inner, a1, y0), p(inner, a1, y1), p(inner, a0, y1), p(inner, a0, y0), accent: accent, emissive: emissive)
                quad(p(inner, a0, y1), p(inner, a1, y1), p(outer, a1, y1), p(outer, a0, y1),
                     accent: topAccent ?? accent, emissive: emissive)
                quad(p(inner, a1, y0), p(inner, a0, y0), p(outer, a0, y0), p(outer, a1, y0), accent: accent, emissive: emissive)
            } else {
                let c1 = SIMD3(center.x, y1, center.y), c0 = SIMD3(center.x, y0, center.y)
                triangle(c1, p(outer, a1, y1), p(outer, a0, y1), accent: topAccent ?? accent, emissive: emissive)
                triangle(c0, p(outer, a0, y0), p(outer, a1, y0), accent: accent, emissive: emissive)
            }
        }
    }

    /// Mirror everything built so far across the XY plane (z → -z), for symmetric parts.
    mutating func mirrorZ(from start: Int) {
        let original = vertices[start...]
        var mirrored: [MeshVertex] = []
        var tri: [MeshVertex] = []
        for v in original {
            var m = v
            m.position.z = -m.position.z
            m.normal.z = -m.normal.z
            tri.append(m)
            if tri.count == 3 {
                mirrored.append(contentsOf: [tri[0], tri[2], tri[1]]) // keep winding
                tri.removeAll(keepingCapacity: true)
            }
        }
        vertices.append(contentsOf: mirrored)
    }

    /// Flat-shaded hull lofted along X through cross-sections, capped at both ends. Each section is
    /// (x, ring of (y, z) points) with sections in increasing x; every ring has the same count and
    /// runs from the top (+Y) towards +Z. `faceAccent` overrides the accent for ring face `i`
    /// (between points `i` and `i + 1`).
    mutating func loftX(_ sections: [(x: Float, ring: [SIMD2<Float>])], accent: Float = 0,
                        faceAccent: [Int: Float] = [:], capEmissive: Float? = nil) {
        guard let first = sections.first, let last = sections.last else { return }
        let n = first.ring.count
        func p(_ s: Int, _ i: Int) -> SIMD3<Float> {
            let q = sections[s].ring[i % n]
            return SIMD3(sections[s].x, q.x, q.y)
        }
        for s in 0..<(sections.count - 1) {
            for i in 0..<n {
                quad(p(s, i), p(s, i + 1), p(s + 1, i + 1), p(s + 1, i), accent: faceAccent[i] ?? accent)
            }
        }
        let c0 = first.ring.reduce(.zero, +) / Float(n), c1 = last.ring.reduce(.zero, +) / Float(n)
        let mid0 = SIMD3(first.x, c0.x, c0.y), mid1 = SIMD3(last.x, c1.x, c1.y)
        let end = sections.count - 1
        for i in 0..<n {
            triangle(mid0, p(0, i + 1), p(0, i), accent: accent, emissive: capEmissive ?? 0)
            triangle(mid1, p(end, i), p(end, i + 1), accent: accent)
        }
    }

    /// Eight-sided warship cross-section at `x`: flat deck (ring face 7), sloped flanks, flat keel.
    static func hullSection(_ x: Float, width w: Float, height h: Float) -> (x: Float, ring: [SIMD2<Float>]) {
        (x, [SIMD2(h, 0.55 * w), SIMD2(0.3 * h, w), SIMD2(-0.5 * h, 0.8 * w), SIMD2(-h, 0.35 * w),
             SIMD2(-h, -0.35 * w), SIMD2(-0.5 * h, -0.8 * w), SIMD2(0.3 * h, -w), SIMD2(h, -0.55 * w)])
    }

    /// Convex outline in the XZ plane (x, z) extruded from `y0` to `y1`.
    mutating func prismY(_ outline: [SIMD2<Float>], from y0: Float, to y1: Float,
                         accent: Float = 0, topAccent: Float? = nil, emissive: Float = 0) {
        var o = outline
        var area: Float = 0
        for i in 0..<o.count {
            let a = o[i], b = o[(i + 1) % o.count]
            area += a.x * b.y - b.x * a.y
        }
        if area > 0 { o.reverse() } // the fan below faces +Y for this winding
        let top = o.map { SIMD3($0.x, y1, $0.y) }, bottom = o.map { SIMD3($0.x, y0, $0.y) }
        for i in 1..<(o.count - 1) {
            triangle(top[0], top[i], top[i + 1], accent: topAccent ?? accent, emissive: emissive)
            triangle(bottom[0], bottom[i + 1], bottom[i], accent: accent, emissive: emissive)
        }
        for i in 0..<o.count {
            let j = (i + 1) % o.count
            quad(bottom[i], bottom[j], top[j], top[i], accent: accent, emissive: emissive)
        }
    }
}

enum BuiltinMeshes {
    /// Elongated hull, swept fins, dorsal spine, twin drives.
    static func arrow() -> [MeshVertex] {
        var b = MeshBuilder()
        b.material = SurfaceMaterial(baseColor: SIMD3(0.74, 0.76, 0.8), roughness: 0.32, metallic: 0.55)
        b.ellipsoid(center: SIMD3(0.05, 0, 0), radii: SIMD3(1.0, 0.16, 0.30))
        b.ellipsoid(center: SIMD3(-0.15, 0.12, 0), radii: SIMD3(0.55, 0.12, 0.10), accent: 1)
        let start = b.vertices.count
        // Swept wing fin.
        b.quad(SIMD3(0.10, 0.02, 0.22), SIMD3(-0.70, 0.02, 0.85), SIMD3(-0.88, 0.0, 0.85), SIMD3(-0.55, 0.0, 0.20))
        b.quad(SIMD3(-0.55, -0.02, 0.20), SIMD3(-0.88, -0.02, 0.85), SIMD3(-0.70, -0.02, 0.85), SIMD3(0.10, -0.02, 0.22))
        b.quad(SIMD3(-0.70, 0.02, 0.85), SIMD3(-0.70, -0.02, 0.85), SIMD3(-0.88, -0.02, 0.85), SIMD3(-0.88, 0.02, 0.85), accent: 1)
        // Drive pod at the wing root.
        b.cylinderX(from: -0.95, to: -0.35, center: SIMD2(0, 0.38), radius: SIMD2(0.07, 0.07),
                    accent: 0.4, capEmissive: 1)
        b.mirrorZ(from: start)
        return b.vertices
    }

    /// Armored spine, heavy prow, forward-swept angular wings.
    static func wedge() -> [MeshVertex] {
        var b = MeshBuilder()
        b.material = SurfaceMaterial(baseColor: SIMD3(0.5, 0.45, 0.4), roughness: 0.5, metallic: 0.6)
        b.box(center: SIMD3(-0.1, 0, 0), half: SIMD3(0.75, 0.12, 0.14))
        b.box(center: SIMD3(0.75, 0, 0), half: SIMD3(0.22, 0.16, 0.20), accent: 1)
        let start = b.vertices.count
        let root0 = SIMD3<Float>(-0.6, 0.0, 0.12), root1 = SIMD3<Float>(0.05, 0.0, 0.12)
        let tip0 = SIMD3<Float>(0.15, -0.12, 0.95), tip1 = SIMD3<Float>(0.40, -0.10, 0.90)
        b.quad(root0, root1, tip1, tip0)                             // top
        b.quad(root0, tip0, tip1, root1)                             // bottom
        b.triangle(tip0, tip1, tip1 + SIMD3(0.1, 0.0, 0.08), accent: 1)
        b.box(center: SIMD3(0.18, -0.10, 0.88), half: SIMD3(0.28, 0.04, 0.05), accent: 1) // wingtip cannon
        b.box(center: SIMD3(-0.82, 0.0, 0.18), half: SIMD3(0.10, 0.09, 0.08), emissive: 1)
        b.mirrorZ(from: start)
        return b.vertices
    }

    /// Utility hull: drum body with cargo ring.
    static func disc() -> [MeshVertex] {
        var b = MeshBuilder()
        b.cylinderX(from: -0.8, to: 0.6, center: .zero, radius: SIMD2(0.30, 0.30), segments: 20)
        b.ellipsoid(center: SIMD3(0.6, 0, 0), radii: SIMD3(0.25, 0.30, 0.30), accent: 0.3)
        b.cylinderX(from: -0.25, to: 0.05, center: .zero, radius: SIMD2(0.62, 0.62), segments: 28, accent: 1)
        b.cylinderX(from: -0.95, to: -0.8, center: .zero, radius: SIMD2(0.2, 0.2), emissive: 1)
        return b.vertices
    }

    /// Angular utility hull: crystalline core with spines.
    static func station() -> [MeshVertex] {
        var b = MeshBuilder()
        b.material = SurfaceMaterial(baseColor: SIMD3(0.5, 0.45, 0.4), roughness: 0.5, metallic: 0.6)
        let top = SIMD3<Float>(0, 0.55, 0), bottom = SIMD3<Float>(0, -0.45, 0)
        let ring = (0..<6).map { i -> SIMD3<Float> in
            let a = Float(i) / 6 * 2 * .pi
            return SIMD3(cos(a) * 0.75, 0, sin(a) * 0.55)
        }
        for i in 0..<6 {
            let a = ring[i], c = ring[(i + 1) % 6]
            b.triangle(top, c, a, accent: i % 2 == 0 ? 1 : 0)
            b.triangle(bottom, a, c)
        }
        b.box(center: SIMD3(-0.85, 0, 0), half: SIMD3(0.12, 0.10, 0.18), emissive: 1)
        b.box(center: SIMD3(0.75, 0, 0), half: SIMD3(0.35, 0.05, 0.05), accent: 1)
        return b.vertices
    }

    /// Command station: central spire, habitat ring on spokes, docking arms.
    static func starbase() -> [MeshVertex] {
        var b = MeshBuilder()
        b.ellipsoid(center: SIMD3(0, 0.05, 0), radii: SIMD3(0.26, 0.55, 0.26), accent: 0.25)
        b.cylinderY(center: .zero, radius: 0.08, from: 0.5, to: 0.85, segments: 10, accent: 1)
        b.ellipsoid(center: SIMD3(0, 0.88, 0), radii: SIMD3(0.06, 0.06, 0.06), emissive: 1)
        b.annulusY(inner: 0.72, outer: 0.92, from: -0.07, to: 0.07, segments: 48, topAccent: 1, outerEmissive: 0.35)
        b.annulusY(inner: 0.30, outer: 0.42, from: -0.16, to: -0.04, segments: 24, accent: 1)
        for k in 0..<4 {
            let a = Float(k) / 4 * 2 * .pi + .pi / 4
            let mid = SIMD3(cos(a) * 0.56, 0, sin(a) * 0.56)
            let half = SIMD3(abs(cos(a)) * 0.17 + 0.03, 0.03, abs(sin(a)) * 0.17 + 0.03)
            b.box(center: mid, half: half)
        }
        // Docking arms fore and aft.
        b.box(center: SIMD3(0.98, 0, 0), half: SIMD3(0.08, 0.04, 0.12), accent: 1)
        b.box(center: SIMD3(-0.98, 0, 0), half: SIMD3(0.08, 0.04, 0.12), accent: 1)
        b.box(center: SIMD3(1.06, 0, 0), half: SIMD3(0.01, 0.03, 0.10), emissive: 1)
        return b.vertices
    }

    /// Shipyard: open frame of rails and gantries around an empty slip.
    static func yard() -> [MeshVertex] {
        var b = MeshBuilder()
        for z: Float in [-0.5, 0.5] {
            b.box(center: SIMD3(0, 0, z), half: SIMD3(0.95, 0.05, 0.06))
            b.box(center: SIMD3(0, 0.3, z), half: SIMD3(0.9, 0.035, 0.04), accent: 1)
            for x: Float in stride(from: -0.8, through: 0.8, by: 0.4) {
                b.box(center: SIMD3(x, 0.15, z), half: SIMD3(0.025, 0.15, 0.025))
                b.box(center: SIMD3(x, 0.15, z * 0.9), half: SIMD3(0.02, 0.02, 0.02), emissive: 1)
            }
        }
        for x: Float in [-0.85, -0.1, 0.65] {
            b.box(center: SIMD3(x, 0.32, 0), half: SIMD3(0.04, 0.03, 0.5), accent: 0.6)
        }
        b.box(center: SIMD3(-0.95, 0.05, 0), half: SIMD3(0.08, 0.12, 0.55))
        b.cylinderY(center: SIMD2(-0.95, 0), radius: 0.1, from: 0.17, to: 0.45, segments: 12, accent: 1)
        b.ellipsoid(center: SIMD3(-0.95, 0.5, 0), radii: SIMD3(0.12, 0.07, 0.12), emissive: 0.6)
        return b.vertices
    }

    /// Refinery: processing core ringed by storage tanks.
    static func refinery() -> [MeshVertex] {
        var b = MeshBuilder()
        b.cylinderY(center: .zero, radius: 0.32, from: -0.25, to: 0.25, segments: 24, topAccent: 1)
        b.ellipsoid(center: SIMD3(0, 0.28, 0), radii: SIMD3(0.22, 0.14, 0.22), emissive: 0.5)
        for k in 0..<3 {
            let a = Float(k) / 3 * 2 * .pi + .pi / 3
            let c = SIMD3(cos(a) * 0.68, 0, sin(a) * 0.68)
            b.ellipsoid(center: c, radii: SIMD3(0.26, 0.26, 0.26), accent: 0.15)
            b.box(center: c * 0.55, half: SIMD3(0.07 + abs(cos(a)) * 0.12, 0.05, 0.07 + abs(sin(a)) * 0.12))
        }
        b.box(center: SIMD3(0.65, 0, 0), half: SIMD3(0.35, 0.04, 0.06), accent: 1)
        b.box(center: SIMD3(1.0, 0, 0), half: SIMD3(0.03, 0.08, 0.14), emissive: 1)
        return b.vertices
    }

    /// Small support platform: hex hub, dome, antenna mast.
    static func outpost() -> [MeshVertex] {
        var b = MeshBuilder()
        b.annulusY(inner: 0, outer: 0.75, from: -0.12, to: 0.08, segments: 6, topAccent: 1, outerEmissive: 0.25)
        b.ellipsoid(center: SIMD3(0, 0.1, 0), radii: SIMD3(0.42, 0.3, 0.42))
        b.cylinderY(center: SIMD2(0.35, 0.3), radius: 0.03, from: 0.05, to: 0.75, segments: 6, accent: 1)
        b.ellipsoid(center: SIMD3(0.35, 0.78, 0.3), radii: SIMD3(0.05, 0.05, 0.05), emissive: 1)
        for k in 0..<3 {
            let a = Float(k) / 3 * 2 * .pi
            b.box(center: SIMD3(cos(a) * 0.82, -0.02, sin(a) * 0.82), half: SIMD3(0.09, 0.06, 0.09), accent: 0.5)
        }
        return b.vertices
    }

    /// Defense platform: armoured base ring, rotating dome, paired barrels facing forward (+X).
    static func turret() -> [MeshVertex] {
        var b = MeshBuilder()
        b.material = .darkHull
        b.annulusY(inner: 0, outer: 0.95, from: -0.28, to: -0.12, segments: 8, topAccent: 1)
        b.material = .hull
        b.cylinderY(center: .zero, radius: 0.62, from: -0.12, to: 0.12, segments: 16)
        b.ellipsoid(center: SIMD3(0, 0.14, 0), radii: SIMD3(0.52, 0.34, 0.52), accent: 0.35)
        for z: Float in [-0.17, 0.17] {
            b.cylinderX(from: 0.2, to: 1.05, center: SIMD2(0.22, z), radius: SIMD2(0.07, 0.07), accent: 0.2, capEmissive: 1)
        }
        b.box(center: SIMD3(-0.45, 0.25, 0), half: SIMD3(0.12, 0.09, 0.2), emissive: 0.8)
        return b.vertices
    }

    /// Epoch II and III station meshes by model name.
    static var laterEpochStations: [(String, () -> [MeshVertex])] { [
        ("builtin:starbase_ii", starbaseII), ("builtin:starbase_iii", starbaseIII),
        ("builtin:refinery_ii", refineryII), ("builtin:refinery_iii", refineryIII),
        ("builtin:yard_ii", yardII), ("builtin:yard_iii", yardIII),
        ("builtin:outpost_ii", outpostII), ("builtin:outpost_iii", outpostIII),
        ("builtin:turret_ii", turretII), ("builtin:turret_iii", turretIII),
    ] }

    // MARK: - Later-epoch stations
    //
    // Each station grows through the epochs from its Epoch I plan: same footprint and signature parts
    // (the starbase's ring and spire, the refinery's tank cluster and boom, the yard's open slip, the
    // outpost's hex platform and mast, the turret's forward barrels), with more modules, rings, lit
    // windows and height. Epoch II stays within a ~1.15 bounding radius, Epoch III within ~1.3.

    /// Spoke from radius `r0` to `r1` at angle `a` and height `y`.
    private static func spoke(_ b: inout MeshBuilder, angle a: Float, from r0: Float, to r1: Float, y: Float,
                              half: SIMD2<Float> = SIMD2(0.025, 0.025), accent: Float = 0) {
        let dir = SIMD3<Float>(cos(a), 0, sin(a))
        b.beam(from: dir * r0 + SIMD3(0, y, 0), to: dir * r1 + SIMD3(0, y, 0), half: half, accent: accent)
    }

    /// Small emissive beacon.
    private static func beacon(_ b: inout MeshBuilder, _ p: SIMD3<Float>, radius r: Float = 0.05) {
        b.ellipsoid(center: p, radii: SIMD3(repeating: r), slices: 8, stacks: 4, emissive: 1)
    }

    /// Docking arm on the ring's rim at angle `a`: accent pylon with a lit berth face at its end.
    private static func dockingArm(_ b: inout MeshBuilder, angle a: Float, from r0: Float, to r1: Float,
                                   half: SIMD2<Float> = SIMD2(0.12, 0.04)) {
        let dir = SIMD3<Float>(cos(a), 0, sin(a))
        b.beam(from: dir * r0, to: dir * r1, half: half, accent: 1)
        b.beam(from: dir * r1, to: dir * (r1 + 0.02), half: SIMD2(half.x * 0.85, half.y * 0.75), emissive: 1)
    }

    /// Epoch II starbase: taller spindle and mast, a second habitat ring above the first, lit window
    /// bands, rim habitat pods, a lower spire and docking arms on all four sides.
    static func starbaseII() -> [MeshVertex] {
        var b = MeshBuilder()
        b.ellipsoid(center: SIMD3(0, 0.08, 0), radii: SIMD3(0.28, 0.66, 0.28), slices: 20, stacks: 12, accent: 0.25)
        b.cylinderY(center: .zero, radius: 0.31, from: -0.06, to: 0.06, segments: 20)
        b.windowRing(radius: 0.311, y: 0, count: 16)
        b.annulusY(inner: 0, outer: 0.24, from: 0.36, to: 0.42, segments: 16, accent: 1)
        b.windowRing(radius: 0.241, y: 0.39, count: 12, height: 0.01)
        // Mast and beacon.
        b.cylinderY(center: .zero, radius: 0.08, from: 0.6, to: 0.98, segments: 10, accent: 1)
        b.annulusY(inner: 0, outer: 0.13, from: 0.76, to: 0.8, segments: 12, outerEmissive: 0.6)
        beacon(&b, SIMD3(0, 1.02, 0), radius: 0.06)
        // Main habitat ring (Epoch I's), now windowed, with four rim pods.
        b.annulusY(inner: 0.72, outer: 0.92, from: -0.07, to: 0.07, segments: 48, topAccent: 1, outerEmissive: 0.25)
        b.windowRing(radius: 0.921, y: 0, count: 36)
        // Upper ring on cardinal spokes.
        b.annulusY(inner: 0.46, outer: 0.56, from: 0.26, to: 0.34, segments: 32, topAccent: 1)
        b.windowRing(radius: 0.561, y: 0.3, count: 20, height: 0.012)
        b.annulusY(inner: 0.30, outer: 0.42, from: -0.16, to: -0.04, segments: 24, accent: 1)
        for k in 0..<4 {
            let a = Float(k) / 4 * 2 * .pi + .pi / 4
            spoke(&b, angle: a, from: 0.25, to: 0.74, y: 0, half: SIMD2(0.04, 0.03))
            spoke(&b, angle: a - .pi / 4, from: 0.2, to: 0.48, y: 0.3, half: SIMD2(0.02, 0.02))
            let pod = SIMD3(cos(a) * 0.82, 0.12, sin(a) * 0.82)
            b.box(center: pod, half: SIMD3(0.07, 0.05, 0.07), accent: 0.5)
            b.box(center: pod + SIMD3(0, 0.055, 0), half: SIMD3(0.04, 0.008, 0.04), emissive: 0.8)
            dockingArm(&b, angle: Float(k) / 4 * 2 * .pi, from: 0.9, to: 1.06)
        }
        // Lower spire.
        b.cylinderY(center: .zero, radius: 0.06, from: -0.8, to: -0.5, segments: 10)
        beacon(&b, SIMD3(0, -0.82, 0), radius: 0.04)
        return b.vertices
    }

    /// Epoch III starbase: a grand three-ring citadel. Wider armoured main ring, upper and lower rings,
    /// eight spokes, a tiered spire with a lit crown, a deep lower spire and long docking arms.
    static func starbaseIII() -> [MeshVertex] {
        var b = MeshBuilder()
        b.ellipsoid(center: SIMD3(0, 0.05, 0), radii: SIMD3(0.32, 0.74, 0.32), slices: 20, stacks: 12, accent: 0.25)
        b.cylinderY(center: .zero, radius: 0.36, from: -0.08, to: 0.08, segments: 24)
        b.windowRing(radius: 0.361, y: 0.035, count: 20)
        b.windowRing(radius: 0.361, y: -0.035, count: 20, phase: 0.5)
        b.annulusY(inner: 0, outer: 0.28, from: 0.4, to: 0.48, segments: 20, accent: 1)
        b.windowRing(radius: 0.281, y: 0.44, count: 16, height: 0.012)
        // Tiered spire with a lit crown ring and beacon.
        b.cylinderY(center: .zero, radius: 0.1, from: 0.6, to: 0.92, segments: 12, accent: 1)
        b.annulusY(inner: 0, outer: 0.16, from: 0.9, to: 0.96, segments: 12, outerEmissive: 0.8)
        b.cylinderY(center: .zero, radius: 0.045, from: 0.96, to: 1.18, segments: 8, accent: 0.5)
        beacon(&b, SIMD3(0, 1.22, 0), radius: 0.05)
        b.annulusY(inner: 0.22, outer: 0.27, from: 0.8, to: 0.84, segments: 24, topAccent: 1, outerEmissive: 0.9)
        for k in 0..<4 {
            spoke(&b, angle: Float(k) / 4 * 2 * .pi, from: 0.08, to: 0.23, y: 0.82, half: SIMD2(0.012, 0.012))
        }
        // Main ring: wider, windowed in two rows, armour plates on top between faction-coloured trim.
        b.annulusY(inner: 0.74, outer: 0.98, from: -0.08, to: 0.08, segments: 48, topAccent: 1, outerEmissive: 0.25)
        b.windowRing(radius: 0.981, y: 0.035, count: 44)
        b.windowRing(radius: 0.981, y: -0.035, count: 44, phase: 0.5)
        b.material = .darkHull
        for k in 0..<8 {
            let a = (Float(k) + 0.5) / 8 * 2 * .pi, da: Float = 0.2
            b.beam(from: SIMD3(cos(a - da) * 0.86, 0.1, sin(a - da) * 0.86),
                   to: SIMD3(cos(a + da) * 0.86, 0.1, sin(a + da) * 0.86), half: SIMD2(0.09, 0.025))
        }
        b.material = .hull
        // Upper and lower rings.
        b.annulusY(inner: 0.5, outer: 0.62, from: 0.3, to: 0.4, segments: 36, topAccent: 1)
        b.windowRing(radius: 0.621, y: 0.35, count: 24)
        b.annulusY(inner: 0.42, outer: 0.54, from: -0.38, to: -0.28, segments: 32, accent: 0.3)
        b.windowRing(radius: 0.541, y: -0.33, count: 20)
        b.annulusY(inner: 0.30, outer: 0.42, from: -0.16, to: -0.04, segments: 24, accent: 1)
        for k in 0..<8 {
            let a = Float(k) / 8 * 2 * .pi + .pi / 8
            spoke(&b, angle: a, from: 0.3, to: 0.76, y: 0, half: SIMD2(0.035, 0.03))
        }
        for k in 0..<4 {
            let a = Float(k) / 4 * 2 * .pi
            spoke(&b, angle: a + .pi / 4, from: 0.22, to: 0.52, y: 0.35, half: SIMD2(0.02, 0.02))
            spoke(&b, angle: a, from: 0.2, to: 0.44, y: -0.33, half: SIMD2(0.02, 0.02))
            // Habitat pods on the rim between the arms, long docking arms on the axes.
            let pod = SIMD3(cos(a + .pi / 4) * 0.86, 0.15, sin(a + .pi / 4) * 0.86)
            b.ellipsoid(center: pod, radii: SIMD3(0.09, 0.06, 0.09), slices: 10, stacks: 5, accent: 0.5)
            b.windowRing(center: SIMD2(pod.x, pod.z), radius: 0.091, y: 0.15, count: 6, height: 0.01)
            dockingArm(&b, angle: a, from: 0.96, to: 1.14, half: SIMD2(0.13, 0.05))
        }
        // Lower spire.
        b.cylinderY(center: .zero, radius: 0.08, from: -0.98, to: -0.55, segments: 10, accent: 0.4)
        b.annulusY(inner: 0, outer: 0.12, from: -0.78, to: -0.74, segments: 12, outerEmissive: 0.8)
        beacon(&b, SIMD3(0, -1.0, 0), radius: 0.045)
        return b.vertices
    }

    /// Refinery tank: storage capsule with an accent band round its waist.
    private static func tank(_ b: inout MeshBuilder, at c: SIMD3<Float>, radius r: Float, height h: Float,
                             bands: [Float] = [0]) {
        b.ellipsoid(center: c, radii: SIMD3(r, h, r), slices: 16, stacks: 8, accent: 0.15)
        for y in bands {
            let w = r * (1 - (y / h) * (y / h)).squareRoot()
            b.annulusY(center: SIMD2(c.x, c.z), inner: w - 0.02, outer: w + 0.02, from: c.y + y - 0.025,
                       to: c.y + y + 0.025, segments: 16, accent: 1)
        }
    }

    /// Epoch II refinery: taller windowed core under a crowned dome and flare stack, the three tanks
    /// grown into banded capsules with two more between them, a manifold ring, and a processing
    /// module on the forward boom.
    static func refineryII() -> [MeshVertex] {
        var b = MeshBuilder()
        b.cylinderY(center: .zero, radius: 0.34, from: -0.3, to: 0.32, segments: 24, topAccent: 1)
        b.windowRing(radius: 0.341, y: 0.12, count: 18)
        b.windowRing(radius: 0.341, y: -0.12, count: 18, phase: 0.5)
        b.annulusY(inner: 0, outer: 0.26, from: 0.32, to: 0.38, segments: 20, accent: 0.4)
        b.ellipsoid(center: SIMD3(0, 0.38, 0), radii: SIMD3(0.2, 0.15, 0.2), slices: 16, stacks: 8, emissive: 0.5)
        // Flare stack.
        b.cylinderY(center: SIMD2(-0.2, -0.12), radius: 0.035, from: 0.32, to: 0.78, segments: 8, accent: 0.6)
        beacon(&b, SIMD3(-0.2, 0.8, -0.12), radius: 0.045)
        for k in 0..<3 {
            let a = Float(k) / 3 * 2 * .pi + .pi / 3
            let c = SIMD3(cos(a) * 0.68, 0, sin(a) * 0.68)
            tank(&b, at: c, radius: 0.26, height: 0.36)
            b.box(center: c * 0.55, half: SIMD3(0.07 + abs(cos(a)) * 0.12, 0.05, 0.07 + abs(sin(a)) * 0.12))
            beacon(&b, c + SIMD3(0, 0.37, 0), radius: 0.03)
        }
        for a in [Float.pi * 2 / 3, .pi * 4 / 3] {
            tank(&b, at: SIMD3(cos(a) * 0.6, -0.05, sin(a) * 0.6), radius: 0.15, height: 0.2)
        }
        b.annulusY(inner: 0.5, outer: 0.55, from: -0.02, to: 0.04, segments: 32)
        // Boom with a processing module and the lit transfer face.
        b.box(center: SIMD3(0.65, 0, 0), half: SIMD3(0.35, 0.04, 0.06), accent: 1)
        b.box(center: SIMD3(0.7, 0, 0), half: SIMD3(0.1, 0.09, 0.12))
        b.box(center: SIMD3(0.7, 0.03, 0), half: SIMD3(0.07, 0.012, 0.121), emissive: 0.9)
        b.box(center: SIMD3(1.0, 0, 0), half: SIMD3(0.03, 0.1, 0.16), emissive: 1)
        return b.vertices
    }

    /// Epoch III refinery: an industrial complex. Armoured, many-windowed core with a second tier,
    /// twin flare stacks, tall double-banded capsule tanks with secondary tanks between, two manifold
    /// rings, a heavy boom with two modules and a keel funnel underneath.
    static func refineryIII() -> [MeshVertex] {
        var b = MeshBuilder()
        b.cylinderY(center: .zero, radius: 0.38, from: -0.34, to: 0.38, segments: 24, topAccent: 1)
        for (y, phase) in [(Float(0.08), Float(0)), (-0.04, 0.5), (-0.24, 0)] {
            b.windowRing(radius: 0.381, y: y, count: 22, phase: phase)
        }
        b.material = .darkHull
        b.annulusY(inner: 0, outer: 0.41, from: 0.2, to: 0.27, segments: 24)
        b.annulusY(inner: 0, outer: 0.41, from: -0.16, to: -0.1, segments: 24)
        b.material = .hull
        b.cylinderY(center: .zero, radius: 0.26, from: 0.38, to: 0.52, segments: 20, accent: 0.3, topAccent: 1)
        b.windowRing(radius: 0.261, y: 0.45, count: 16)
        b.ellipsoid(center: SIMD3(0, 0.52, 0), radii: SIMD3(0.18, 0.13, 0.18), slices: 16, stacks: 8, emissive: 0.5)
        // Twin flare stacks.
        for z: Float in [-0.13, 0.13] {
            b.cylinderY(center: SIMD2(-0.22, z), radius: 0.04, from: 0.38, to: 0.96, segments: 8, accent: 0.6)
            b.annulusY(center: SIMD2(-0.22, z), inner: 0, outer: 0.06, from: 0.7, to: 0.73, segments: 8, outerEmissive: 0.8)
            beacon(&b, SIMD3(-0.22, 0.99, z), radius: 0.045)
        }
        for k in 0..<3 {
            let a = Float(k) / 3 * 2 * .pi + .pi / 3
            let c = SIMD3(cos(a) * 0.7, 0, sin(a) * 0.7)
            tank(&b, at: c, radius: 0.27, height: 0.42, bands: [-0.16, 0.16])
            b.cylinderY(center: SIMD2(c.x, c.z), radius: 0.09, from: 0.38, to: 0.46, segments: 10, accent: 0.5)
            beacon(&b, c + SIMD3(0, 0.48, 0), radius: 0.035)
            b.box(center: c * 0.55, half: SIMD3(0.07 + abs(cos(a)) * 0.14, 0.07, 0.07 + abs(sin(a)) * 0.14))
        }
        for a in [Float.pi * 2 / 3, .pi * 4 / 3] {
            tank(&b, at: SIMD3(cos(a) * 0.62, -0.02, sin(a) * 0.62), radius: 0.18, height: 0.28)
        }
        b.annulusY(inner: 0.52, outer: 0.57, from: 0.1, to: 0.16, segments: 32, topAccent: 1)
        b.annulusY(inner: 0.52, outer: 0.57, from: -0.16, to: -0.1, segments: 32)
        // Keel funnel.
        b.material = .darkHull
        b.cylinderY(center: .zero, radius: 0.22, from: -0.56, to: -0.34, segments: 16)
        b.material = .hull
        b.annulusY(inner: 0, outer: 0.24, from: -0.5, to: -0.46, segments: 16, outerEmissive: 0.8)
        // Heavy boom, two modules, wider lit transfer face.
        b.box(center: SIMD3(0.68, 0, 0), half: SIMD3(0.32, 0.05, 0.07), accent: 1)
        b.box(center: SIMD3(0.56, 0, 0), half: SIMD3(0.08, 0.1, 0.13))
        b.box(center: SIMD3(0.82, 0, 0), half: SIMD3(0.08, 0.1, 0.13))
        for x: Float in [0.56, 0.82] {
            b.box(center: SIMD3(x, 0.04, 0), half: SIMD3(0.06, 0.012, 0.131), emissive: 0.9)
        }
        b.box(center: SIMD3(1.02, 0, 0), half: SIMD3(0.03, 0.12, 0.18), emissive: 1)
        return b.vertices
    }

    /// Epoch II shipyard: the Epoch I slip with a third, higher rail level, more gantries carrying lit
    /// crane trolleys, a keel cradle lit down the centreline, side modules and a taller control tower.
    static func yardII() -> [MeshVertex] {
        var b = MeshBuilder()
        for z: Float in [-0.5, 0.5] {
            b.box(center: SIMD3(0, 0, z), half: SIMD3(0.95, 0.05, 0.06))
            b.box(center: SIMD3(0, 0.27, z), half: SIMD3(0.88, 0.035, 0.04), accent: 1)
            b.box(center: SIMD3(0, 0.5, z), half: SIMD3(0.82, 0.03, 0.035))
            for x: Float in stride(from: -0.8, through: 0.8, by: 0.4) {
                b.box(center: SIMD3(x, 0.25, z), half: SIMD3(0.025, 0.25, 0.025))
                b.box(center: SIMD3(x, 0.15, z * 0.9), half: SIMD3(0.02, 0.02, 0.02), emissive: 1)
                b.box(center: SIMD3(x, 0.4, z * 0.9), half: SIMD3(0.02, 0.02, 0.02), emissive: 1)
            }
            // Side modules outboard of the lower rail.
            for x: Float in [-0.45, 0.25] {
                b.box(center: SIMD3(x, 0.02, z * 1.2), half: SIMD3(0.16, 0.06, 0.05), accent: 0.3)
                b.box(center: SIMD3(x, 0.03, z * 1.3), half: SIMD3(0.13, 0.012, 0.002), emissive: 0.9)
            }
        }
        for x: Float in [-0.6, -0.15, 0.3, 0.7] {
            b.box(center: SIMD3(x, 0.52, 0), half: SIMD3(0.04, 0.03, 0.52), accent: 0.6)
            b.box(center: SIMD3(x, 0.47, 0.12), half: SIMD3(0.05, 0.025, 0.05), emissive: 0.7)
        }
        // Keel cradle with centreline guide lights.
        b.material = .darkHull
        for x: Float in stride(from: -0.7, through: 0.7, by: 0.35) {
            b.box(center: SIMD3(x, 0.02, 0), half: SIMD3(0.04, 0.03, 0.14))
        }
        b.material = .hull
        b.box(center: SIMD3(0.05, -0.02, 0), half: SIMD3(0.8, 0.01, 0.012), emissive: 0.8)
        // Control block and tower.
        b.box(center: SIMD3(-0.95, 0.05, 0), half: SIMD3(0.08, 0.14, 0.55))
        b.box(center: SIMD3(-0.871, 0.1, 0), half: SIMD3(0.002, 0.015, 0.4), emissive: 0.8)
        b.cylinderY(center: SIMD2(-0.92, 0), radius: 0.1, from: 0.19, to: 0.56, segments: 12, accent: 1)
        b.windowRing(center: SIMD2(-0.92, 0), radius: 0.101, y: 0.42, count: 10)
        b.ellipsoid(center: SIMD3(-0.92, 0.6, 0), radii: SIMD3(0.12, 0.07, 0.12), slices: 16, stacks: 8, emissive: 0.6)
        return b.vertices
    }

    /// Epoch III shipyard: a grand dock. Three armoured rail levels, bridge cranes with trolleys,
    /// habitat strips along both sides, a hull taking shape in the slip, lit portal towers at the
    /// mouth and a twin-tower command block aft.
    static func yardIII() -> [MeshVertex] {
        var b = MeshBuilder()
        for z: Float in [-0.5, 0.5] {
            b.material = .darkHull
            b.box(center: SIMD3(0, 0, z), half: SIMD3(0.95, 0.07, 0.07)) // armoured base rail
            b.material = .hull
            b.box(center: SIMD3(0, 0.09, z * 1.06), half: SIMD3(0.9, 0.02, 0.035), accent: 1)
            b.box(center: SIMD3(0, 0.3, z), half: SIMD3(0.88, 0.035, 0.045), accent: 1)
            b.box(center: SIMD3(0, 0.56, z), half: SIMD3(0.84, 0.035, 0.04))
            for x: Float in stride(from: -0.8, through: 0.8, by: 0.2) {
                b.box(center: SIMD3(x, 0.3, z), half: SIMD3(0.022, 0.28, 0.022))
                for y: Float in [0.17, 0.43] {
                    b.box(center: SIMD3(x + 0.1, y, z * 0.9), half: SIMD3(0.018, 0.018, 0.018), emissive: 1)
                }
            }
            // Habitat strip along the outside with two window rows.
            b.box(center: SIMD3(-0.1, 0.12, z * 1.24), half: SIMD3(0.7, 0.1, 0.05), accent: 0.3)
            for y: Float in [0.08, 0.16] {
                b.box(center: SIMD3(-0.1, y, z * 1.34), half: SIMD3(0.66, 0.012, 0.002), emissive: 0.9)
            }
            b.box(center: SIMD3(-0.1, 0.225, z * 1.24), half: SIMD3(0.72, 0.008, 0.055), accent: 1)
            // Portal tower at the mouth.
            b.cylinderY(center: SIMD2(0.86, z), radius: 0.06, from: 0.0, to: 0.66, segments: 10, accent: 0.6)
            beacon(&b, SIMD3(0.86, 0.69, z), radius: 0.04)
        }
        // Bridge cranes with trolleys.
        for x: Float in [-0.55, -0.1, 0.35, 0.75] {
            b.box(center: SIMD3(x, 0.6, 0), half: SIMD3(0.045, 0.035, 0.54), accent: 0.6)
            b.box(center: SIMD3(x, 0.53, -0.1), half: SIMD3(0.06, 0.03, 0.06))
            b.box(center: SIMD3(x, 0.495, -0.1), half: SIMD3(0.04, 0.006, 0.04), emissive: 1)
        }
        // A hull taking shape in the slip: keel, then framing ribs.
        b.material = .darkHull
        for x: Float in stride(from: -0.7, through: 0.7, by: 0.35) {
            b.box(center: SIMD3(x, 0.02, 0), half: SIMD3(0.04, 0.03, 0.16))
        }
        b.material = .hull
        b.box(center: SIMD3(-0.1, 0.1, 0), half: SIMD3(0.6, 0.04, 0.05), accent: 0.3)
        for x: Float in stride(from: -0.55, through: 0.4, by: 0.19) {
            let s = 1 - abs(x + 0.1) / 0.8
            for side: Float in [-1, 1] {
                b.beam(from: SIMD3(x, 0.1, side * 0.04), to: SIMD3(x, 0.1 + 0.14 * s, side * 0.2 * s),
                       half: SIMD2(0.012, 0.012))
            }
        }
        b.box(center: SIMD3(0.05, -0.04, 0), half: SIMD3(0.85, 0.01, 0.012), emissive: 0.8)
        // Command block aft with twin towers and a bridge between them.
        b.box(center: SIMD3(-0.95, 0.08, 0), half: SIMD3(0.09, 0.18, 0.58))
        b.box(center: SIMD3(-0.859, 0.08, 0), half: SIMD3(0.002, 0.012, 0.45), emissive: 0.8)
        b.box(center: SIMD3(-0.859, 0.17, 0), half: SIMD3(0.002, 0.012, 0.45), emissive: 0.8)
        for z: Float in [-0.25, 0.25] {
            b.cylinderY(center: SIMD2(-0.92, z), radius: 0.09, from: 0.26, to: 0.7, segments: 12, accent: 1)
            b.windowRing(center: SIMD2(-0.92, z), radius: 0.091, y: 0.5, count: 10)
            b.windowRing(center: SIMD2(-0.92, z), radius: 0.091, y: 0.6, count: 10, phase: 0.5)
            b.ellipsoid(center: SIMD3(-0.92, 0.72, z), radii: SIMD3(0.1, 0.06, 0.1), slices: 12, stacks: 6, emissive: 0.6)
        }
        b.box(center: SIMD3(-0.92, 0.62, 0), half: SIMD3(0.05, 0.04, 0.17), accent: 0.5)
        return b.vertices
    }

    /// Epoch II outpost: the hex platform gains a second tier and a lit band, the dome rises, a second
    /// mast and a sensor dish join the first, and six pods ring the rim.
    static func outpostII() -> [MeshVertex] {
        var b = MeshBuilder()
        b.annulusY(inner: 0, outer: 0.78, from: -0.14, to: 0.08, segments: 6, topAccent: 1, outerEmissive: 0.2)
        b.annulusY(inner: 0.7, outer: 0.79, from: -0.06, to: -0.03, segments: 6, outerEmissive: 1)
        b.annulusY(inner: 0, outer: 0.54, from: 0.08, to: 0.18, segments: 6, topAccent: 0.6)
        b.annulusY(inner: 0.48, outer: 0.545, from: 0.12, to: 0.14, segments: 6, outerEmissive: 1)
        b.ellipsoid(center: SIMD3(0, 0.18, 0), radii: SIMD3(0.38, 0.3, 0.38))
        b.windowRing(radius: 0.36, y: 0.28, count: 14, height: 0.012)
        b.cylinderY(center: SIMD2(0.35, 0.3), radius: 0.035, from: 0.1, to: 0.88, segments: 6, accent: 1)
        beacon(&b, SIMD3(0.35, 0.91, 0.3))
        b.cylinderY(center: SIMD2(-0.3, -0.36), radius: 0.025, from: 0.1, to: 0.62, segments: 6, accent: 1)
        beacon(&b, SIMD3(-0.3, 0.65, -0.36), radius: 0.04)
        // Sensor dish on a short post.
        b.cylinderY(center: SIMD2(-0.32, 0.3), radius: 0.025, from: 0.12, to: 0.36, segments: 6)
        b.ellipsoid(center: SIMD3(-0.32, 0.38, 0.3), radii: SIMD3(0.13, 0.03, 0.13), slices: 12, stacks: 4, accent: 0.5)
        for k in 0..<6 {
            let a = Float(k) / 6 * 2 * .pi
            let p = SIMD3(cos(a) * 0.84, -0.02, sin(a) * 0.84)
            b.box(center: p, half: SIMD3(0.09, 0.07, 0.09), accent: 0.5)
            b.box(center: p + SIMD3(0, 0.075, 0), half: SIMD3(0.05, 0.008, 0.05), emissive: 0.8)
        }
        return b.vertices
    }

    /// Epoch III outpost: a three-tier hex ziggurat under a domed spire with a lit sensor collar,
    /// both masts taller, and an outer habitat ring on six spokes carrying six pods.
    static func outpostIII() -> [MeshVertex] {
        var b = MeshBuilder()
        b.annulusY(inner: 0, outer: 0.8, from: -0.16, to: 0.08, segments: 6, topAccent: 1, outerEmissive: 0.2)
        b.annulusY(inner: 0.72, outer: 0.81, from: -0.08, to: -0.05, segments: 6, outerEmissive: 1)
        b.annulusY(inner: 0, outer: 0.6, from: 0.08, to: 0.2, segments: 6, topAccent: 0.6)
        b.annulusY(inner: 0.54, outer: 0.605, from: 0.13, to: 0.15, segments: 6, outerEmissive: 1)
        b.annulusY(inner: 0, outer: 0.42, from: 0.2, to: 0.31, segments: 6, topAccent: 1)
        b.annulusY(inner: 0.37, outer: 0.425, from: 0.245, to: 0.265, segments: 6, outerEmissive: 1)
        b.ellipsoid(center: SIMD3(0, 0.31, 0), radii: SIMD3(0.3, 0.26, 0.3))
        b.windowRing(radius: 0.285, y: 0.4, count: 12, height: 0.012)
        // Central spire with a sensor collar.
        b.cylinderY(center: .zero, radius: 0.05, from: 0.5, to: 1.02, segments: 8, accent: 1)
        b.annulusY(inner: 0.11, outer: 0.15, from: 0.76, to: 0.79, segments: 16, outerEmissive: 1)
        for k in 0..<3 {
            spoke(&b, angle: Float(k) / 3 * 2 * .pi, from: 0.04, to: 0.12, y: 0.775, half: SIMD2(0.01, 0.01))
        }
        beacon(&b, SIMD3(0, 1.06, 0), radius: 0.05)
        b.cylinderY(center: SIMD2(0.38, 0.32), radius: 0.035, from: 0.1, to: 0.86, segments: 6, accent: 1)
        beacon(&b, SIMD3(0.38, 0.89, 0.32))
        b.cylinderY(center: SIMD2(-0.32, -0.38), radius: 0.03, from: 0.1, to: 0.7, segments: 6, accent: 1)
        beacon(&b, SIMD3(-0.32, 0.73, -0.38), radius: 0.04)
        b.cylinderY(center: SIMD2(-0.36, 0.3), radius: 0.025, from: 0.14, to: 0.42, segments: 6)
        b.ellipsoid(center: SIMD3(-0.36, 0.44, 0.3), radii: SIMD3(0.14, 0.03, 0.14), slices: 12, stacks: 4, accent: 0.5)
        // Outer habitat ring on spokes, with pods.
        b.annulusY(inner: 0.92, outer: 1.0, from: -0.04, to: 0.04, segments: 36, topAccent: 1, outerEmissive: 0.3)
        b.windowRing(radius: 1.001, y: 0, count: 36, height: 0.012)
        for k in 0..<6 {
            let a = Float(k) / 6 * 2 * .pi
            spoke(&b, angle: a + .pi / 6, from: 0.68, to: 0.93, y: 0, half: SIMD2(0.03, 0.025))
            let p = SIMD3(cos(a) * 0.96, 0.02, sin(a) * 0.96)
            b.ellipsoid(center: p, radii: SIMD3(0.1, 0.08, 0.1), slices: 10, stacks: 5, accent: 0.5)
            b.windowRing(center: SIMD2(p.x, p.z), radius: 0.1, y: 0.04, count: 6, height: 0.01)
        }
        return b.vertices
    }

    /// Epoch II turret: stepped armoured base, a windowed drum, longer twin barrels behind a mantlet
    /// with lit muzzles, missile pods on both flanks and a sensor mast aft.
    static func turretII() -> [MeshVertex] {
        var b = MeshBuilder()
        b.material = .darkHull
        b.annulusY(inner: 0, outer: 0.98, from: -0.3, to: -0.12, segments: 8, topAccent: 1)
        b.annulusY(inner: 0, outer: 0.76, from: -0.12, to: -0.05, segments: 8)
        b.material = .hull
        b.annulusY(inner: 0.9, outer: 0.985, from: -0.24, to: -0.2, segments: 8, outerEmissive: 0.8)
        b.cylinderY(center: .zero, radius: 0.6, from: -0.05, to: 0.16, segments: 16)
        b.windowRing(radius: 0.601, y: 0.05, count: 16, height: 0.012)
        b.ellipsoid(center: SIMD3(0, 0.16, 0), radii: SIMD3(0.5, 0.36, 0.5), accent: 0.35)
        b.box(center: SIMD3(0.42, 0.24, 0), half: SIMD3(0.1, 0.1, 0.28), accent: 0.5)
        for z: Float in [-0.18, 0.18] {
            b.cylinderX(from: 0.3, to: 1.04, center: SIMD2(0.24, z), radius: SIMD2(0.07, 0.07), accent: 0.2)
            b.cylinderX(from: 0.94, to: 1.06, center: SIMD2(0.24, z), radius: SIMD2(0.09, 0.09), segments: 12, accent: 1)
            b.cylinderX(from: 1.06, to: 1.07, center: SIMD2(0.24, z), radius: SIMD2(0.05, 0.05), segments: 10, emissive: 0.7)
        }
        // Flank missile pods.
        for z: Float in [-0.6, 0.6] {
            b.box(center: SIMD3(0.02, 0.1, z), half: SIMD3(0.18, 0.08, 0.08), accent: 1)
            for (dy, dz): (Float, Float) in [(-0.03, -0.03), (-0.03, 0.03), (0.03, -0.03), (0.03, 0.03)] {
                b.box(center: SIMD3(0.2, 0.1 + dy, z + dz), half: SIMD3(0.002, 0.018, 0.018), emissive: 0.9)
            }
        }
        b.box(center: SIMD3(-0.45, 0.25, 0), half: SIMD3(0.14, 0.1, 0.22), emissive: 0.8)
        b.cylinderY(center: SIMD2(-0.3, 0), radius: 0.025, from: 0.4, to: 0.72, segments: 6, accent: 1)
        beacon(&b, SIMD3(-0.3, 0.75, 0), radius: 0.04)
        return b.vertices
    }

    /// Epoch III turret: a fortress battery. Heavier stepped octagonal base with a lit band, quad barrels
    /// in two stacked pairs behind a wide mantlet, twin flank missile batteries, radiator fins and a
    /// sensor spire on the dome.
    static func turretIII() -> [MeshVertex] {
        var b = MeshBuilder()
        b.material = .darkHull
        b.annulusY(inner: 0, outer: 1.04, from: -0.34, to: -0.14, segments: 8, topAccent: 1)
        b.annulusY(inner: 0, outer: 0.84, from: -0.14, to: -0.06, segments: 8, topAccent: 0.5)
        for k in 0..<8 {
            let a = (Float(k) + 0.5) / 8 * 2 * .pi
            b.beam(from: SIMD3(cos(a) * 0.84, -0.1, sin(a) * 0.84), to: SIMD3(cos(a) * 1.0, -0.1, sin(a) * 1.0),
                   half: SIMD2(0.06, 0.05))
        }
        b.material = .hull
        b.annulusY(inner: 0.96, outer: 1.045, from: -0.28, to: -0.24, segments: 8, outerEmissive: 1)
        b.cylinderY(center: .zero, radius: 0.64, from: -0.06, to: 0.18, segments: 16)
        b.windowRing(radius: 0.641, y: 0.03, count: 18, height: 0.012)
        b.windowRing(radius: 0.641, y: 0.11, count: 18, height: 0.012, phase: 0.5)
        b.ellipsoid(center: SIMD3(0, 0.18, 0), radii: SIMD3(0.54, 0.4, 0.54), accent: 0.35)
        b.cylinderY(center: .zero, radius: 0.04, from: 0.5, to: 0.86, segments: 8, accent: 1)
        b.annulusY(inner: 0, outer: 0.1, from: 0.66, to: 0.69, segments: 10, outerEmissive: 0.9)
        beacon(&b, SIMD3(0, 0.89, 0), radius: 0.045)
        // Mantlet and quad barrels.
        b.box(center: SIMD3(0.44, 0.29, 0), half: SIMD3(0.12, 0.16, 0.32), accent: 0.5)
        b.box(center: SIMD3(0.44, 0.46, 0), half: SIMD3(0.1, 0.012, 0.3), accent: 1)
        for y: Float in [0.21, 0.37] {
            for z: Float in [-0.17, 0.17] {
                b.cylinderX(from: 0.36, to: 1.1, center: SIMD2(y, z), radius: SIMD2(0.065, 0.065), segments: 12, accent: 0.2)
                b.cylinderX(from: 1.0, to: 1.12, center: SIMD2(y, z), radius: SIMD2(0.085, 0.085), segments: 12, accent: 1)
                b.cylinderX(from: 1.12, to: 1.13, center: SIMD2(y, z), radius: SIMD2(0.045, 0.045), segments: 10,
                            emissive: 0.7)
            }
        }
        // Flank missile batteries.
        for z: Float in [-0.64, 0.64] {
            b.box(center: SIMD3(0.0, 0.14, z), half: SIMD3(0.24, 0.12, 0.1), accent: 1)
            for dy: Float in [-0.06, 0, 0.06] {
                for dz: Float in [-0.04, 0.04] {
                    b.box(center: SIMD3(0.24, 0.14 + dy, z + dz), half: SIMD3(0.002, 0.02, 0.02), emissive: 0.9)
                }
            }
        }
        // Power block and radiator fins aft.
        b.box(center: SIMD3(-0.48, 0.27, 0), half: SIMD3(0.15, 0.11, 0.24), emissive: 0.8)
        for z: Float in [-0.16, -0.05, 0.05, 0.16] {
            b.box(center: SIMD3(-0.62, 0.36, z), half: SIMD3(0.1, 0.1, 0.008), accent: 0.4)
        }
        return b.vertices
    }

    /// Battleship: long armoured hull with a flared, heavy prow, broadside turret blisters down both
    /// flanks, a forward main turret and a stepped aft superstructure.
    static func battleship() -> [MeshVertex] {
        var b = MeshBuilder()
        b.material = SurfaceMaterial(baseColor: SIMD3(0.52, 0.53, 0.56), roughness: 0.48, metallic: 0.7)
        b.loftX([
            MeshBuilder.hullSection(-0.96, width: 0.15, height: 0.11),
            MeshBuilder.hullSection(-0.74, width: 0.21, height: 0.14),
            MeshBuilder.hullSection(0.34, width: 0.21, height: 0.14),
            MeshBuilder.hullSection(0.54, width: 0.28, height: 0.17), // armoured prow flare
            MeshBuilder.hullSection(0.82, width: 0.25, height: 0.15),
            MeshBuilder.hullSection(0.97, width: 0.12, height: 0.09),
            MeshBuilder.hullSection(1.03, width: 0.03, height: 0.04),
        ])
        // Prow armour band and dorsal stripe in faction colour.
        b.box(center: SIMD3(0.66, 0.17, 0), half: SIMD3(0.12, 0.012, 0.13), accent: 1)
        b.box(center: SIMD3(-0.15, 0.145, 0), half: SIMD3(0.48, 0.008, 0.025), accent: 1)
        // Forward main turret, twin barrels to the bow.
        b.cylinderY(center: SIMD2(0.30, 0), radius: 0.085, from: 0.14, to: 0.21, segments: 10, topAccent: 0.5)
        for z: Float in [-0.035, 0.035] {
            b.cylinderX(from: 0.36, to: 0.58, center: SIMD2(0.18, z), radius: SIMD2(0.016, 0.016), segments: 6)
        }
        // Stepped superstructure and bridge.
        b.box(center: SIMD3(-0.42, 0.19, 0), half: SIMD3(0.24, 0.06, 0.11))
        b.box(center: SIMD3(-0.48, 0.28, 0), half: SIMD3(0.12, 0.04, 0.07), accent: 0.5)
        b.box(center: SIMD3(-0.355, 0.285, 0), half: SIMD3(0.006, 0.015, 0.06), emissive: 1)
        b.cylinderY(center: SIMD2(-0.52, 0), radius: 0.02, from: 0.32, to: 0.44, segments: 6)
        // Drives.
        for z: Float in [-0.09, 0, 0.09] {
            b.cylinderX(from: -1.04, to: -0.9, center: SIMD2(0, z), radius: SIMD2(0.05, 0.05), segments: 10,
                        accent: 0.3, capEmissive: 1)
        }
        // Broadside batteries: sponson, turret and a barrel pair pointing outboard, mirrored to port.
        let start = b.vertices.count
        for x: Float in [-0.55, -0.3, -0.05, 0.2] {
            b.box(center: SIMD3(x, 0.03, 0.22), half: SIMD3(0.075, 0.05, 0.05))
            b.cylinderY(center: SIMD2(x, 0.25), radius: 0.06, from: 0.06, to: 0.12, segments: 8, topAccent: 1)
            for dx: Float in [-0.022, 0.022] {
                b.box(center: SIMD3(x + dx, 0.09, 0.36), half: SIMD3(0.01, 0.01, 0.08))
            }
        }
        b.mirrorZ(from: start)
        return b.vertices
    }

    /// Carrier: broad hull under a long flat flight deck with an angled port extension, a glowing
    /// hangar mouth between two bow prongs, and an island superstructure offset to starboard.
    static func carrier() -> [MeshVertex] {
        var b = MeshBuilder()
        b.loftX([
            MeshBuilder.hullSection(-0.92, width: 0.28, height: 0.11),
            MeshBuilder.hullSection(-0.7, width: 0.34, height: 0.13),
            MeshBuilder.hullSection(0.5, width: 0.34, height: 0.13),
            MeshBuilder.hullSection(0.72, width: 0.28, height: 0.1),
        ])
        // Flight deck: main slab, two bow prongs around the hangar, angled port extension.
        b.material = .darkHull
        b.box(center: SIMD3(-0.13, 0.16, 0), half: SIMD3(0.81, 0.025, 0.36))
        for z: Float in [-0.25, 0.25] {
            b.box(center: SIMD3(0.82, 0.16, z), half: SIMD3(0.14, 0.025, 0.11))
            b.box(center: SIMD3(0.82, 0.04, z), half: SIMD3(0.12, 0.09, 0.09)) // prong hull below
        }
        b.prismY([SIMD2(-0.55, -0.35), SIMD2(0.42, -0.35), SIMD2(0.22, -0.55), SIMD2(-0.4, -0.5)],
                 from: 0.135, to: 0.185)
        // Hangar mouth: recessed bay between the prongs, lit from inside.
        b.box(center: SIMD3(0.70, 0.07, 0), half: SIMD3(0.04, 0.09, 0.14), emissive: 0.9)
        b.box(center: SIMD3(0.83, -0.03, 0), half: SIMD3(0.13, 0.02, 0.14))
        // Deck markings: lit centreline and faction-coloured edge stripes.
        b.box(center: SIMD3(-0.1, 0.187, 0), half: SIMD3(0.7, 0.003, 0.01), emissive: 0.7)
        b.box(center: SIMD3(0.0, 0.188, -0.43), half: SIMD3(0.3, 0.003, 0.01), emissive: 0.5)
        b.material = .hull
        for z: Float in [-0.345, 0.345] {
            b.box(center: SIMD3(-0.13, 0.17, z), half: SIMD3(0.8, 0.02, 0.018), accent: 1)
        }
        // Island to starboard: block, bridge windows, mast.
        b.box(center: SIMD3(-0.22, 0.27, 0.29), half: SIMD3(0.15, 0.09, 0.05), accent: 0.4)
        b.box(center: SIMD3(-0.25, 0.39, 0.29), half: SIMD3(0.08, 0.03, 0.04), accent: 1)
        b.box(center: SIMD3(-0.068, 0.31, 0.29), half: SIMD3(0.005, 0.02, 0.04), emissive: 1)
        b.cylinderY(center: SIMD2(-0.28, 0.29), radius: 0.015, from: 0.42, to: 0.55, segments: 6)
        // Drives.
        for z: Float in [-0.24, -0.08, 0.08, 0.24] {
            b.cylinderX(from: -1.02, to: -0.88, center: SIMD2(0, z), radius: SIMD2(0.055, 0.055), segments: 10,
                        accent: 0.3, capEmissive: 1)
        }
        return b.vertices
    }

    /// Command ship: tall ornate hull with swept flanges and a keel fin, a tiered tower rising to a
    /// spire, and a lit antenna ring around it.
    static func command() -> [MeshVertex] {
        var b = MeshBuilder()
        b.material = SurfaceMaterial(baseColor: SIMD3(0.7, 0.68, 0.64), roughness: 0.3, metallic: 0.7)
        b.loftX([
            MeshBuilder.hullSection(-0.88, width: 0.16, height: 0.12),
            MeshBuilder.hullSection(-0.5, width: 0.28, height: 0.18),
            MeshBuilder.hullSection(0.1, width: 0.25, height: 0.16),
            MeshBuilder.hullSection(0.62, width: 0.13, height: 0.1),
            MeshBuilder.hullSection(1.0, width: 0.02, height: 0.025),
        ], faceAccent: [7: 0.6])
        // Tiered command tower, bridge windows, spire with beacon.
        b.box(center: SIMD3(-0.3, 0.23, 0), half: SIMD3(0.26, 0.07, 0.15))
        b.box(center: SIMD3(-0.32, 0.35, 0), half: SIMD3(0.16, 0.05, 0.1), accent: 1)
        b.box(center: SIMD3(-0.155, 0.36, 0), half: SIMD3(0.006, 0.02, 0.085), emissive: 1)
        b.cylinderY(center: SIMD2(-0.34, 0), radius: 0.06, from: 0.4, to: 0.52, segments: 10)
        b.cylinderY(center: SIMD2(-0.34, 0), radius: 0.025, from: 0.52, to: 0.86, segments: 8, accent: 1)
        b.ellipsoid(center: SIMD3(-0.34, 0.88, 0), radii: SIMD3(0.035, 0.035, 0.035), slices: 8, stacks: 4, emissive: 1)
        // Antenna ring on four spokes.
        b.annulusY(center: SIMD2(-0.34, 0), inner: 0.27, outer: 0.32, from: 0.6, to: 0.64, segments: 32,
                   topAccent: 1, outerEmissive: 0.5)
        for k in 0..<4 {
            let a = Float(k) / 4 * 2 * .pi + .pi / 4
            let mid = SIMD3(-0.34 + cos(a) * 0.15, 0.62, sin(a) * 0.15)
            b.box(center: mid, half: SIMD3(abs(cos(a)) * 0.12 + 0.01, 0.008, abs(sin(a)) * 0.12 + 0.01))
        }
        // Prow lance and forward sensor dish.
        b.cylinderX(from: 0.6, to: 1.12, center: SIMD2(0.05, 0), radius: SIMD2(0.018, 0.018), segments: 6, accent: 1)
        b.ellipsoid(center: SIMD3(0.35, 0.17, 0), radii: SIMD3(0.07, 0.03, 0.07), slices: 10, stacks: 5, emissive: 0.4)
        // Keel fin.
        b.quad(SIMD3(-0.75, -0.15, 0.01), SIMD3(-0.15, -0.15, 0.01), SIMD3(-0.45, -0.42, 0.01), SIMD3(-0.8, -0.42, 0.01))
        b.quad(SIMD3(-0.8, -0.42, -0.01), SIMD3(-0.45, -0.42, -0.01), SIMD3(-0.15, -0.15, -0.01), SIMD3(-0.75, -0.15, -0.01))
        b.box(center: SIMD3(-0.62, -0.42, 0), half: SIMD3(0.18, 0.012, 0.015), accent: 1)
        // Drives.
        for (y, z): (Float, Float) in [(0.04, -0.09), (0.04, 0.09), (-0.07, 0)] {
            b.cylinderX(from: -0.98, to: -0.84, center: SIMD2(y, z), radius: SIMD2(0.05, 0.05), segments: 10,
                        accent: 0.3, capEmissive: 1)
        }
        // Swept flanges with accent trailing edges, mirrored to port.
        let start = b.vertices.count
        let r0 = SIMD3<Float>(0.15, 0.02, 0.2), r1 = SIMD3<Float>(-0.62, 0.02, 0.24)
        let t0 = SIMD3<Float>(-0.5, 0.1, 0.58), t1 = SIMD3<Float>(-0.82, 0.1, 0.6)
        b.quad(r0, r1, t1, t0)
        b.quad(r0 - SIMD3(0, 0.04, 0), t0 - SIMD3(0, 0.04, 0), t1 - SIMD3(0, 0.04, 0), r1 - SIMD3(0, 0.04, 0))
        b.quad(t0, t1, t1 - SIMD3(0, 0.04, 0), t0 - SIMD3(0, 0.04, 0), accent: 1)
        b.ellipsoid(center: SIMD3(-0.66, 0.08, 0.6), radii: SIMD3(0.14, 0.035, 0.035), slices: 8, stacks: 4, accent: 1)
        b.mirrorZ(from: start)
        return b.vertices
    }

    /// Fighter: tiny delta-wing interceptor with a needle nose, canted twin tails and one drive.
    static func fighter() -> [MeshVertex] {
        var b = MeshBuilder()
        b.material = SurfaceMaterial(baseColor: SIMD3(0.72, 0.74, 0.78), roughness: 0.3, metallic: 0.6)
        b.ellipsoid(center: SIMD3(0.0, 0, 0), radii: SIMD3(1.0, 0.11, 0.12), slices: 10, stacks: 6)
        b.ellipsoid(center: SIMD3(0.3, 0.08, 0), radii: SIMD3(0.25, 0.07, 0.07), slices: 8, stacks: 4, emissive: 0.5)
        b.cylinderX(from: -0.98, to: -0.78, center: .zero, radius: SIMD2(0.08, 0.08), segments: 8, capEmissive: 1)
        let start = b.vertices.count
        // Delta wing: thin wedge, faction-coloured on top.
        let nose = SIMD3<Float>(0.45, 0, 0.06), root = SIMD3<Float>(-0.8, 0, 0.06), tip = SIMD3<Float>(-0.72, -0.04, 0.74)
        let up = SIMD3<Float>(0, 0.025, 0)
        b.triangle(nose + up, root + up, tip + up, accent: 1)
        b.triangle(nose - up, tip - up, root - up)
        b.quad(nose - up, nose + up, tip + up, tip - up)
        b.quad(tip - up, tip + up, root + up, root - up)
        // Wingtip cannon.
        b.cylinderX(from: -0.78, to: -0.3, center: SIMD2(-0.04, 0.74), radius: SIMD2(0.025, 0.025), segments: 6)
        // Canted tail fin.
        b.quad(SIMD3(-0.45, 0.03, 0.08), SIMD3(-0.8, 0.03, 0.08), SIMD3(-0.9, 0.32, 0.2), SIMD3(-0.72, 0.32, 0.2), accent: 0.6)
        b.quad(SIMD3(-0.72, 0.32, 0.18), SIMD3(-0.9, 0.32, 0.18), SIMD3(-0.8, 0.03, 0.06), SIMD3(-0.45, 0.03, 0.06), accent: 0.6)
        b.mirrorZ(from: start)
        return b.vertices
    }

    /// Strike craft: stubby armoured bomber with a blunt nose, short straight wings carrying
    /// ordnance pods, and twin heavy drives.
    static func strikecraft() -> [MeshVertex] {
        var b = MeshBuilder()
        b.material = SurfaceMaterial(baseColor: SIMD3(0.5, 0.5, 0.48), roughness: 0.55, metallic: 0.55)
        b.loftX([
            MeshBuilder.hullSection(-0.7, width: 0.24, height: 0.17),
            MeshBuilder.hullSection(0.35, width: 0.26, height: 0.18),
            MeshBuilder.hullSection(0.75, width: 0.17, height: 0.12),
            MeshBuilder.hullSection(0.85, width: 0.1, height: 0.07),
        ], faceAccent: [7: 1])
        b.box(center: SIMD3(0.5, 0.17, 0), half: SIMD3(0.16, 0.05, 0.09), emissive: 0.5) // canopy
        let start = b.vertices.count
        // Straight stub wing, ordnance pod at the tip, heavy drive nacelle at the root.
        b.box(center: SIMD3(-0.15, -0.02, 0.4), half: SIMD3(0.26, 0.045, 0.2))
        b.box(center: SIMD3(-0.32, 0.03, 0.42), half: SIMD3(0.09, 0.005, 0.16), accent: 1)
        b.cylinderX(from: -0.5, to: 0.45, center: SIMD2(-0.06, 0.66), radius: SIMD2(0.1, 0.1), segments: 8, accent: 0.5)
        b.ellipsoid(center: SIMD3(0.45, -0.06, 0.66), radii: SIMD3(0.12, 0.1, 0.1), slices: 8, stacks: 4)
        b.cylinderX(from: -0.98, to: -0.25, center: SIMD2(0.04, 0.27), radius: SIMD2(0.12, 0.12), segments: 10,
                    capEmissive: 1)
        b.mirrorZ(from: start)
        return b.vertices
    }

    enum Mineral {
        case kyrium, veridium
    }

    /// Coherent lattice noise keeps erosion continuous across shared mesh vertices.
    private static func rockNoise(_ p: SIMD3<Float>, seed: UInt32) -> Float {
        let cell = SIMD3<Int32>(floor(p))
        let f = p - floor(p)
        let s = f * f * (3 - 2 * f)
        func corner(_ x: Int32, _ y: Int32, _ z: Int32) -> Float {
            var h = seed
            h ^= UInt32(bitPattern: cell.x + x) &* 0x8da6b343
            h ^= UInt32(bitPattern: cell.y + y) &* 0xd8163841
            h ^= UInt32(bitPattern: cell.z + z) &* 0xcb1ab31f
            h = (h ^ (h >> 16)) &* 0x7feb352d
            h = (h ^ (h >> 15)) &* 0x846ca68b
            return Float((h ^ (h >> 16)) & 0xffff) / 65535 - 0.5
        }
        func interpolate(_ a: Float, _ b: Float, _ t: Float) -> Float { a + (b - a) * t }
        let bottom = interpolate(interpolate(corner(0, 0, 0), corner(1, 0, 0), s.x),
                                 interpolate(corner(0, 1, 0), corner(1, 1, 0), s.x), s.y)
        let top = interpolate(interpolate(corner(0, 0, 1), corner(1, 0, 1), s.x),
                              interpolate(corner(0, 1, 1), corner(1, 1, 1), s.x), s.y)
        return interpolate(bottom, top, s.z)
    }

    /// Preserve sharp fracture planes without letting fine ridges invert the averaged normal.
    private static func rockNormal(_ smooth: SIMD3<Float>, face: SIMD3<Float>, faceting: Float) -> SIMD3<Float> {
        let faceContribution = max(faceting, 0.12 - dot(smooth, face))
        return normalize(smooth + face * faceContribution)
    }

    /// Rings on either side of a shear plane. The inner rings are lower than the chipped
    /// lips, so the metallic ore is exposed in a recessed seam even without its glow.
    private static func kyriumRock(point: (SIMD3<Float>) -> SIMD3<Float>,
                                   surface: (SIMD3<Float>) -> SurfaceMaterial, seed: UInt32) -> [MeshVertex] {
        var b = MeshBuilder()
        let cuts: [(x: Float, depth: Float)] = [
            (-1, 0), (-0.96, 0), (-0.89, 0), (-0.78, 0), (-0.64, 0), (-0.50, 0),
            (-0.34, 0), (-0.20, 0), (-0.117, 0), (-0.075, 0.08), (0.005, 0.13), (0.067, 0.076),
            (0.128, 0), (0.21, 0), (0.35, 0), (0.53, 0), (0.69, 0), (0.82, 0), (0.93, 0), (1, 0),
        ]
        let segments = 34
        let directions = cuts.map { cut in
            (0..<segments).map { i in
                let a = Float(i) * (2 * .pi / Float(segments))
                let ring = SIMD3<Float>(0.51, cos(a), sin(a))
                let fold = 0.11 * sin(a * 2 + 0.4) + 0.23 * rockNoise(ring * 2.7, seed: seed)
                let spread = 1 + 0.72 * rockNoise(ring * 3, seed: seed &+ 21) * (1 - abs(cut.x))
                let x = max(-1, min(1, cut.x + (fold + cut.x * (spread - 1)) * (1 - abs(cut.x))))
                let r = sqrt(max(0, 1 - x * x))
                return SIMD3(x, cos(a) * r, sin(a) * r)
            }
        }
        let rings = cuts.indices.map { k in
            directions[k].map { direction in
                let pocket = 0.53 + rockNoise(direction * 3.4, seed: seed &+ 9)
                return point(direction) * (1 - cuts[k].depth * pocket * 1.9)
            }
        }
        let normals = rings.indices.map { k in
            rings[k].indices.map { i -> SIMD3<Float> in
                if k == 0 || k == rings.count - 1 { return directions[k][i] }
                let angular = rings[k][(i + 1) % segments] - rings[k][(i + segments - 1) % segments]
                let across = rings[k + 1][i] - rings[k - 1][i]
                return normalize(cross(angular, across))
            }
        }
        for k in 0..<(rings.count - 1) {
            for i in 0..<segments {
                let j = (i + 1) % segments
                let sample = directions[k][i]
                let vein = rockNoise(sample * 6, seed: seed &+ 72)
                let metallicFace = (9...10).contains(k) && vein > -0.13
                let oxidizedWall = (8...11).contains(k)
                func addFace(_ corners: [(Int, Int)]) {
                    let points = corners.map { rings[$0.0][$0.1] }
                    let face = normalize(cross(points[1] - points[0], points[2] - points[0]))
                    for (index, corner) in corners.enumerated() {
                        let (ring, segment) = corner
                        var material = surface(directions[ring][segment])
                        var accent: Float = 0
                        var glow: Float = 0
                        if metallicFace {
                            let gold = max(0, 0.44 + vein)
                            material.baseColor = mix(SIMD3(0.13, 0.06, 0.026), SIMD3(0.51, 0.22, 0.055), t: gold)
                            material.roughness = 0.50 - gold * 0.27
                            material.metallic = 0.63 + gold * 0.21
                            accent = 0.25 + 0.38 * gold
                            glow = 0.05 + 0.18 * gold
                        } else if oxidizedWall {
                            material.baseColor *= 0.64
                            material.roughness = 0.80
                        }
                        let n = rockNormal(normals[ring][segment], face: face, faceting: metallicFace ? 2.7 : 0.28)
                        b.material = material
                        b.vertices.append(b.vertex(points[index], n, accent: accent, emissive: glow))
                    }
                }
                // The two end rings collapse to their shared pole.
                if k > 0 { addFace([(k, i), (k, j), (k + 1, j)]) }
                if k < rings.count - 2 { addFace([(k, i), (k + 1, j), (k + 1, i)]) }
            }
        }
        return b.vertices
    }

    /// Basalt rubble for the belt, with optional exposed ore on the deposit's main body.
    /// Everything is generated once per mesh library and shared by the field's instances.
    static func rock(seed: UInt32, mineral: Mineral? = nil) -> [MeshVertex] {
        var b = MeshBuilder()
        let phase = Float(seed) * 2.39996
        let axis = normalize(SIMD3<Float>(0.48, 1, -0.22))
        let fracture = normalize(SIMD3<Float>(0.37, -0.48, -0.73))
        let extent: SIMD3<Float> = switch mineral {
        case .kyrium: SIMD3(1.08, 0.66, 0.82)
        case .veridium: SIMD3(0.88, 0.5, 0.81)
        case nil: SIMD3(1.07, 0.74 + 0.13 * sin(phase), 0.88 + 0.14 * cos(phase))
        }
        let stone: SurfaceMaterial = switch mineral {
        case .kyrium: SurfaceMaterial(baseColor: SIMD3(0.19, 0.14, 0.105), roughness: 0.83, metallic: 0.06)
        case .veridium: SurfaceMaterial(baseColor: SIMD3(0.105, 0.145, 0.151), roughness: 0.82, metallic: 0.06)
        case nil: SurfaceMaterial(baseColor: SIMD3(0.215, 0.191, 0.166), roughness: 0.87, metallic: 0.04)
        }

        func stratum(_ direction: SIMD3<Float>) -> Float {
            dot(direction, axis) * 4.2 + rockNoise(direction * 4.1, seed: seed &+ 2) * 0.8
        }

        func point(_ direction: SIMD3<Float>) -> SIMD3<Float> {
            let broad = rockNoise(direction * 2.6, seed: seed) * 0.45
            let broken = rockNoise(direction * 7.8, seed: seed &+ 4) * 0.21
            let grain = rockNoise(direction * 14.3, seed: seed &+ 7) * 0.05
            let ledge = pow(max(0, dot(direction, fracture)), 4) * 0.16
            let layers = max(0, sin(stratum(direction) * .pi)) * 0.026
            let radius = 0.89 + broad + broken + grain - ledge - layers
            return extent * direction * radius
        }

        func surface(_ direction: SIMD3<Float>) -> SurfaceMaterial {
            let oxidation = rockNoise(direction * 4, seed: seed &+ 20)
            let mottling = rockNoise(direction * 15, seed: seed &+ 30)
            let grain = rockNoise(direction * 33, seed: seed &+ 40)
            let band = max(0, cos(stratum(direction) * .pi))
            let shading = 0.95 + oxidation * 0.73 + mottling * 0.33 + grain * 0.14
            let sediment = SIMD3<Float>(0.036, 0.029, 0.021) * band
            return SurfaceMaterial(baseColor: stone.baseColor * shading + sediment,
                                   roughness: stone.roughness + grain * 0.18 - band * 0.075,
                                   metallic: stone.metallic)
        }

        func normal(_ direction: SIMD3<Float>) -> SIMD3<Float> {
            let reference = abs(direction.y) < 0.96 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
            let tangent = normalize(cross(reference, direction)) * 0.019
            let bitangent = cross(direction, tangent)
            let dx = point(normalize(direction + tangent)) - point(normalize(direction - tangent))
            let dy = point(normalize(direction + bitangent)) - point(normalize(direction - bitangent))
            return normalize(cross(dx, dy))
        }

        if mineral == .kyrium {
            return kyriumRock(point: point, surface: surface, seed: seed)
        }

        // An icosahedron has even facets without the poles and seam of a latitude/longitude grid.
        let g: Float = (1 + sqrt(5)) / 2
        let corners: [SIMD3<Float>] = [
            SIMD3(-1, g, 0), SIMD3(1, g, 0), SIMD3(-1, -g, 0), SIMD3(1, -g, 0),
            SIMD3(0, -1, g), SIMD3(0, 1, g), SIMD3(0, -1, -g), SIMD3(0, 1, -g),
            SIMD3(g, 0, -1), SIMD3(g, 0, 1), SIMD3(-g, 0, -1), SIMD3(-g, 0, 1),
        ].map { normalize($0) }
        let faces: [(Int, Int, Int)] = [
            (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
            (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
            (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
            (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
        ]
        var samples: [SIMD3<Float>: (point: SIMD3<Float>, normal: SIMD3<Float>, material: SurfaceMaterial)] = [:]
        func sample(_ direction: SIMD3<Float>) -> (point: SIMD3<Float>, normal: SIMD3<Float>, material: SurfaceMaterial) {
            if let cached = samples[direction] { return cached }
            let vertex = (point(direction), normal(direction), surface(direction))
            samples[direction] = vertex
            return vertex
        }

        func addFace(_ a: SIMD3<Float>, _ c: SIMD3<Float>, _ d: SIMD3<Float>, levels: Int) {
            if levels > 0 {
                let ac = normalize(a + c), cd = normalize(c + d), da = normalize(d + a)
                addFace(a, ac, da, levels: levels - 1)
                addFace(c, cd, ac, levels: levels - 1)
                addFace(d, da, cd, levels: levels - 1)
                addFace(ac, cd, da, levels: levels - 1)
                return
            }
            let a = sample(a), c = sample(c), d = sample(d)
            let face = normalize(cross(c.point - a.point, d.point - a.point))

            for vertex in [a, c, d] {
                let n = rockNormal(vertex.normal, face: face, faceting: 0.23)
                b.material = vertex.material
                b.vertices.append(b.vertex(vertex.point, n, accent: 0, emissive: 0))
            }
        }

        for (a, c, d) in faces {
            addFace(corners[a], corners[c], corners[d], levels: 3)
        }

        if mineral == .veridium {
            // Short, irregular intergrowths intersect the host's upper fracture faces.
            let crystals: [(direction: SIMD3<Float>, protrusion: Float, width: Float)] = [
                (SIMD3(-0.28, 0.82, 0.30), 0.18, 0.11), (SIMD3(-0.43, 0.69, 0.43), 0.10, 0.093),
                (SIMD3(-0.10, 0.75, 0.50), 0.095, 0.054), (SIMD3(-0.41, 0.54, 0.72), 0.062, 0.060),
                (SIMD3(0.25, 0.91, 0.06), 0.14, 0.096), (SIMD3(0.39, 0.83, 0.16), 0.080, 0.058),
                (SIMD3(0.08, 0.83, -0.43), 0.094, 0.101), (SIMD3(-0.12, 0.71, -0.57), 0.136, 0.070),
                (SIMD3(0.54, 0.58, -0.42), 0.16, 0.109), (SIMD3(0.65, 0.46, -0.34), 0.08, 0.073),
                (SIMD3(0.21, 0.48, 0.86), 0.104, 0.073), (SIMD3(0.08, 0.47, 0.89), 0.065, 0.061),
            ]
            for (i, crystal) in crystals.enumerated() {
                let direction = normalize(crystal.direction)
                let protrusion = crystal.protrusion
                let root = point(direction)
                let slope = Float(i) * 2.39996
                let axis = normalize(direction + SIMD3(sin(slope) * 0.32, 0.27, cos(slope) * 0.34))
                let side = normalize(cross(axis, SIMD3<Float>(0, 0, 1)))
                let across = cross(axis, side)
                let base = root - direction * 0.09
                let top = root + axis * protrusion
                let edges = 5 + i % 3
                let rim = (0..<edges).map { j in
                    let a = Float(j) * (2 * .pi / Float(edges)) + slope
                    let chips = 0.77 + 0.24 * sin(a * 3 + slope)
                    return (side * cos(a) * 0.83 + across * sin(a)) * crystal.width * chips
                }
                let shoulder = rim.enumerated().map { j, offset in
                    root + axis * protrusion * (0.48 + 0.18 * sin(Float(j) * 2.77 + slope)) + offset
                }
                let crown = rim.enumerated().map { j, offset in
                    top + side * crystal.width * 0.21 + offset * (0.32 + 0.16 * sin(Float(j) * 2.1 + slope))
                }
                for j in 0..<edges {
                    let k = (j + 1) % edges
                    let tint = 0.77 + 0.23 * sin(Float(j) * 1.7 + slope)
                    b.material = SurfaceMaterial(baseColor: SIMD3(0.08, 0.24, 0.198) * tint,
                                                 roughness: 0.58 + 0.07 * sin(Float(j) + slope), metallic: 0.25)
                    b.quad(base + rim[j] * 0.68, base + rim[k] * 0.68, shoulder[k], shoulder[j],
                           accent: 0.44, emissive: 0.06)
                    let glint = (i + j) % 4 == 0
                    b.material = SurfaceMaterial(baseColor: SIMD3(0.09, 0.38, 0.30) * tint,
                                                 roughness: glint ? 0.37 : 0.52, metallic: 0.27)
                    b.quad(shoulder[j], shoulder[k], crown[k], crown[j], accent: 0.60,
                           emissive: glint ? 0.20 : 0.10)
                    b.triangle(crown[j], crown[k], top + side * crystal.width * 0.21, accent: 0.64, emissive: 0.13)
                }
            }
        }
        return b.vertices
    }
}

/// Owns GPU meshes and maps model names (`builtin:arrow`, later asset paths) to ids.
public final class MeshLibrary {
    public private(set) var meshes: [GPUMesh] = []
    private var ids: [String: Int32] = [:]
    private var breakupGroups: [Int32: [String: BreakupPiece]] = [:]
    private var slicedHulls: [Int32: [BreakupPiece]] = [:]
    private let device: MTLDevice
    func meshID(_ key: String) -> Int32? { ids[key] }

    public init(device: MTLDevice) {
        self.device = device
        register("builtin:arrow", BuiltinMeshes.arrow())
        register("builtin:wedge", BuiltinMeshes.wedge())
        register("builtin:disc", BuiltinMeshes.disc())
        register("builtin:station", BuiltinMeshes.station())
        register("builtin:starbase", BuiltinMeshes.starbase())
        register("builtin:yard", BuiltinMeshes.yard())
        register("builtin:refinery", BuiltinMeshes.refinery())
        register("builtin:outpost", BuiltinMeshes.outpost())
        register("builtin:turret", BuiltinMeshes.turret())
        for (name, build) in BuiltinMeshes.laterEpochStations { register(name, build()) }
        register("builtin:battleship", BuiltinMeshes.battleship())
        register("builtin:carrier", BuiltinMeshes.carrier())
        register("builtin:command", BuiltinMeshes.command())
        register("builtin:fighter", BuiltinMeshes.fighter())
        register("builtin:strikecraft", BuiltinMeshes.strikecraft())
        var clamp = MeshBuilder()
        clamp.material = .darkHull
        clamp.box(center: .zero, half: SIMD3(0.44, 0.15, 0.72))
        clamp.material = .hull
        clamp.box(center: SIMD3(0, 0.10, 0.05), half: SIMD3(0.32, 0.11, 0.48), accent: 0.25)
        clamp.box(center: SIMD3(0, 0.03, -0.72), half: SIMD3(0.34, 0.22, 0.12))
        clamp.box(center: SIMD3(0, 0.23, -0.72), half: SIMD3(0.21, 0.025, 0.084), emissive: 0.33)
        register("internal:shipyard-clamp", clamp.vertices)
        var keel = MeshBuilder()
        keel.material = .darkHull
        keel.box(center: SIMD3(0, -0.12, 0), half: SIMD3(0.50, 0.16, 0.15))
        for side in [Float(-1), 1] {
            let root = SIMD3<Float>(-0.34, -0.25, side * 0.15)
            let tip = SIMD3<Float>(0.36, -0.05, side * 0.72)
            keel.material = .hull
            keel.beam(from: root, to: tip, half: SIMD2(0.038, 0.088))
            keel.beam(from: SIMD3(0.36, 0.16, side * 0.15), to: tip, half: SIMD2(0.035, 0.075))
            keel.box(center: SIMD3(0, 0.14, side * 0.18), half: SIMD3(0.50, 0.062, 0.032))
            keel.material = .darkHull
            keel.box(center: tip, half: SIMD3(0.073, 0.12, 0.047))
            keel.material = .plain
            keel.box(center: tip + SIMD3(0, 0.13, 0), half: SIMD3(0.06, 0.015, 0.031), emissive: 0.42)
        }
        register("internal:shipyard-keel", keel.vertices)
        var carriage = MeshBuilder()
        carriage.material = .darkHull
        carriage.box(center: .zero, half: SIMD3(0.95, 0.23, 0.50))
        carriage.material = .hull
        carriage.box(center: SIMD3(0, 0.32, 0), half: SIMD3(0.71, 0.25, 0.35), accent: 0.24)
        for x in [Float(-0.69), 0.69] {
            carriage.box(center: SIMD3(x, 0.02, -0.38), half: SIMD3(0.17, 0.26, 0.26))
            carriage.box(center: SIMD3(x, 0.36, -0.36), half: SIMD3(0.095, 0.045, 0.08), emissive: 0.58)
        }
        register("internal:shipyard-carriage", carriage.vertices)
        var welder = MeshBuilder()
        welder.material = .darkHull
        welder.box(center: SIMD3(0.36, 0, 0), half: SIMD3(0.36, 0.13, 0.17))
        welder.material = .hull
        welder.box(center: SIMD3(0.72, 0, 0), half: SIMD3(0.26, 0.085, 0.104))
        welder.box(center: SIMD3(0.94, 0, 0), half: SIMD3(0.075, 0.20, 0.23), accent: 0.29)
        welder.material = .plain
        welder.box(center: SIMD3(1.015, 0, 0), half: SIMD3(0.016, 0.055, 0.080), emissive: 0.85)
        register("internal:shipyard-welder", welder.vertices)
        var hoist = MeshBuilder()
        hoist.material = .darkHull
        hoist.box(center: SIMD3(0.5, 0, 0), half: SIMD3(0.5, 0.038, 0.038))
        hoist.material = .hull
        hoist.box(center: SIMD3(0.87, 0, 0), half: SIMD3(0.13, 0.085, 0.085))
        register("internal:warforge-hoist", hoist.vertices)
        var plate = MeshBuilder()
        plate.material = .darkHull
        plate.box(center: .zero, half: SIMD3(0.78, 0.11, 0.47))
        plate.material = .hull
        for z in [Float(-0.31), 0, 0.31] {
            plate.beam(from: SIMD3(-0.75, 0.09, z + 0.07), to: SIMD3(0.68, 0.16, z - 0.07),
                       half: SIMD2(0.10, 0.075), accent: 0.31)
        }
        plate.box(center: SIMD3(-0.60, 0.14, 0), half: SIMD3(0.04, 0.032, 0.38), emissive: 0.68)
        register("internal:repair-plate", plate.vertices)
        for i in 0..<4 { register("internal:rock\(i)", BuiltinMeshes.rock(seed: UInt32(i + 1)), rockDetail: true) }
        ids["builtin:asteroid"] = ids["internal:rock2"]
        register("internal:kyrium", BuiltinMeshes.rock(seed: 5, mineral: .kyrium), rockDetail: true)
        register("internal:veridium", BuiltinMeshes.rock(seed: 6, mineral: .veridium), rockDetail: true)
        var sphere = MeshBuilder()
        sphere.material = .plain
        sphere.ellipsoid(center: .zero, radii: SIMD3(repeating: 1), slices: 40, stacks: 20)
        register("internal:shield", sphere.vertices)
    }

    @discardableResult
    func register(_ name: String, _ vertices: [MeshVertex], parts: [MeshPart]? = nil, rockDetail: Bool = false,
                  pointLights: [ModelPointLight] = [], hardpoints: [ModelHardpoint] = []) -> Int32 {
        let buffer = vertices.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
        }
        buffer.label = name
        var radiusSquared: Float = 0
        var halfExtents = SIMD3<Float>.zero
        for vertex in vertices {
            let p = SIMD3(vertex.position.x, vertex.position.y, vertex.position.z)
            radiusSquared = max(radiusSquared, length_squared(p))
            halfExtents = simd_max(halfExtents, abs(p))
        }
        let radius = sqrt(radiusSquared)
        let parts = parts ?? [MeshPart(start: 0, count: vertices.count, texture: nil, normalTexture: nil, normalScale: 0)]
        let authoredOutlets = hardpoints.filter(\.kind.isEngineOutlet).map {
            EngineOutlet(position: $0.position, radius: $0.scale, direction: $0.direction)
        }
        let outlets = !authoredOutlets.isEmpty || name.hasPrefix("internal:")
            ? authoredOutlets : Self.engineOutlets(in: vertices, radius: radius)
        meshes.append(GPUMesh(vertexBuffer: buffer, vertexCount: vertices.count, boundingRadius: radius,
                              halfExtents: halfExtents, parts: parts, engineOutlets: outlets, hardpoints: hardpoints,
                              pointLights: pointLights, rockDetail: rockDetail))
        let id = Int32(meshes.count - 1)
        ids[name] = id
        return id
    }

    /// Read the stern-facing parts of emissive surfaces. This works for built-in hulls and
    /// imported meshes after their modelYaw, using the same coordinate space as the shader.
    private static func engineOutlets(in vertices: [MeshVertex], radius: Float) -> [EngineOutlet] {
        guard let stern = vertices.map(\.position.x).min(), radius > 0 else { return [] }
        struct Surface {
            var weightedPosition = SIMD3<Float>.zero
            var area: Float = 0

            var center: SIMD3<Float> { weightedPosition / area }

            mutating func add(_ point: SIMD3<Float>, area: Float) {
                weightedPosition += point * area
                self.area += area
            }
        }
        var faces: [(center: SIMD3<Float>, area: Float)] = []
        var ownerByVertex: [SIMD3<Float>: Int] = [:]
        var parents: [Int] = []
        func root(_ face: Int) -> Int {
            var index = face
            while parents[index] != index {
                parents[index] = parents[parents[index]]
                index = parents[index]
            }
            return index
        }

        var fallback = Surface()
        for i in stride(from: 0, to: vertices.count - 2, by: 3) {
            let va = vertices[i], vb = vertices[i + 1], vc = vertices[i + 2]
            let a = SIMD3(va.position.x, va.position.y, va.position.z)
            let b = SIMD3(vb.position.x, vb.position.y, vb.position.z)
            let c = SIMD3(vc.position.x, vc.position.y, vc.position.z)
            let center = (a + b + c) / 3
            guard center.x < stern + radius * 0.32 else { continue }
            let facing = cross(b - a, c - a)
            let area = -facing.x * 0.5
            guard area > 1e-6 * radius * radius, -facing.x >= length(facing) * 0.78 else { continue }
            if center.x < stern + radius * 0.085 {
                fallback.add(center, area: area)
            }
            // Higher emission and a minimum area after grouping reject running lights and windows.
            guard min(va.normal.w, vb.normal.w, vc.normal.w) >= 0.32 else { continue }
            let face = faces.count
            faces.append((center, area))
            parents.append(face)
            for vertex in [a, b, c] {
                if let neighbor = ownerByVertex[vertex] {
                    let lhs = root(face), rhs = root(neighbor)
                    parents[max(lhs, rhs)] = min(lhs, rhs)
                } else {
                    ownerByVertex[vertex] = face
                }
            }
        }

        var ports: [Int: Surface] = [:]
        for (face, geometry) in faces.enumerated() {
            ports[root(face), default: Surface()].add(geometry.center, area: geometry.area)
        }
        let portMinArea = radius * radius * 0.0008
        let largest = ports.filter { $0.value.area >= portMinArea }.sorted { lhs, rhs in
            lhs.value.area == rhs.value.area ? lhs.key < rhs.key : lhs.value.area > rhs.value.area
        }.prefix(4)
        let outlets = largest.map { _, surface in
            let start = surface.center - SIMD3(radius * 0.006, 0, 0)
            let width = max(radius * 0.022, min(radius * 0.15, sqrt(surface.area / .pi)))
            return EngineOutlet(position: start, radius: width)
        }
        if !outlets.isEmpty { return outlets }

        // Use a modest centered plume only where an older hull actually has an aft-facing surface.
        guard fallback.area > portMinArea else { return [] }
        return [EngineOutlet(position: SIMD3(stern - radius * 0.008, fallback.center.y, fallback.center.z),
                             radius: radius * 0.035)]
    }

    /// Loads a model file once per (key, yaw) and returns its mesh id. Throws on import errors so
    /// the caller can report them and fall back to a placeholder.
    public func loadModel(key: String, url: URL, yawDegrees: Float = 0) throws -> Int32 {
        let cacheKey = "\(key)@\(yawDegrees)"
        if let id = ids[cacheKey] { return id }
        let model = try ModelImporter.load(url, yawDegrees: yawDegrees)
        let loader = MTKTextureLoader(device: device)
        struct TextureKey: Hashable {
            var source: TextureSource
            var srgb: Bool
        }
        var textures: [TextureKey: MTLTexture] = [:]
        func loadTexture(_ source: TextureSource?, srgb: Bool) -> MTLTexture? {
            guard let source else { return nil }
            let key = TextureKey(source: source, srgb: srgb)
            if let cached = textures[key] { return cached }
            let options: [MTKTextureLoader.Option: Any] = [
                .SRGB: srgb, .generateMipmaps: true, .textureStorageMode: MTLStorageMode.private.rawValue,
            ]
            let texture: MTLTexture?
            switch source {
            case let .encoded(data): texture = try? loader.newTexture(data: data, options: options)
            case let .file(file): texture = try? loader.newTexture(URL: file, options: options)
            case let .modelIO(t): texture = try? loader.newTexture(texture: t, options: options)
            }
            textures[key] = texture
            return texture
        }
        let parts = model.parts.map { part in
            MeshPart(start: part.start, count: part.count, texture: loadTexture(part.texture, srgb: true),
                     normalTexture: loadTexture(part.normalMap?.texture, srgb: false),
                     normalScale: part.normalMap?.scale ?? 0,
                     metallicRoughnessTexture: loadTexture(part.metallicRoughnessMap, srgb: false),
                     occlusionTexture: loadTexture(part.occlusionMap?.texture, srgb: false),
                     occlusionStrength: part.occlusionMap?.strength ?? 0,
                     emissiveTexture: loadTexture(part.emissiveMap, srgb: true))
        }
        let id = register(cacheKey, model.vertices, parts: parts, pointLights: model.pointLights, hardpoints: model.hardpoints)
        registerBreakupGroups(for: id, model: model, parts: parts)
        ids[key] = ids[key] ?? id
        return id
    }

    public func breakupPieces(for mesh: Int32) -> [String: BreakupPiece] { breakupGroups[mesh] ?? [:] }

    /// Cache the cut and its GPU buffers by the imported mesh ID, which includes model yaw.
    public func slicedHull(for mesh: Int32) -> [BreakupPiece] {
        if let pieces = slicedHulls[mesh] { return pieces }
        let pieces = HullFracture.split(meshes[Int(mesh)]).enumerated().map { index, piece in
            let id = register("internal:hull-slice:\(mesh):\(index)", piece.vertices, parts: piece.parts)
            return BreakupPiece(mesh: id, pivot: piece.pivot)
        }
        slicedHulls[mesh] = pieces
        return pieces
    }

    private func registerBreakupGroups(for id: Int32, model: ImportedModel, parts: [MeshPart]) {
        var groups: [String: [MeshPart]] = [:]
        for (part, imported) in zip(parts, model.parts) {
            if let group = imported.breakupGroup { groups[group, default: []].append(part) }
        }
        for (name, parts) in groups.sorted(by: { $0.key < $1.key }) {
            var vertices: [MeshVertex] = []
            var low = SIMD3<Float>(repeating: .infinity)
            var high = -low
            let remapped = parts.map { part in
                let start = vertices.count
                let geometry = model.vertices[part.start..<(part.start + part.count)]
                vertices.append(contentsOf: geometry)
                for vertex in geometry {
                    let p = SIMD3(vertex.position.x, vertex.position.y, vertex.position.z)
                    low = simd_min(low, p)
                    high = simd_max(high, p)
                }
                return MeshPart(start: start, count: part.count, texture: part.texture,
                                normalTexture: part.normalTexture, normalScale: part.normalScale,
                                metallicRoughnessTexture: part.metallicRoughnessTexture,
                                occlusionTexture: part.occlusionTexture, occlusionStrength: part.occlusionStrength,
                                emissiveTexture: part.emissiveTexture)
            }
            let piece = register("internal:breakup:\(id):\(name)", vertices, parts: remapped)
            breakupGroups[id, default: [:]][name] = BreakupPiece(mesh: piece, pivot: (low + high) / 2)
        }
    }

    /// Mesh id for a model reference; unknown models fall back to a visible placeholder.
    public func id(for model: String) -> Int32 {
        ids[model] ?? ids["builtin:wedge"]!
    }
}

extension MeshLibrary {
    /// Benchmarks: a ship-shaped test hull (a stretched ellipsoid in the hull material) with about `triangles`
    /// triangles. Returns its mesh id and the exact count.
    public func benchmarkHull(triangles: Int) -> (id: Int32, triangles: Int) {
        let key = "bench:hull\(triangles)"
        // An ellipsoid of `slices` × `stacks` quads is ~2·slices·stacks triangles; keep slices = 2 × stacks.
        let stacks = max(3, Int((Double(triangles) / 4).squareRoot().rounded()))
        var b = MeshBuilder()
        b.ellipsoid(center: .zero, radii: SIMD3(1, 0.32, 0.22), slices: stacks * 2, stacks: stacks)
        let count = b.vertices.count / 3
        if let existing = idIfLoaded(key) { return (existing, count) }
        return (register(key, b.vertices), count)
    }

    func idIfLoaded(_ key: String) -> Int32? { meshID(key) }
}
