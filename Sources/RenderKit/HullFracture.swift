import simd

/// Splits the normalized hull once, while retaining each original material draw range.
enum HullFracture {
    struct Piece {
        var vertices: [MeshVertex] = []
        var parts: [MeshPart] = []

        var pivot: SIMD3<Float> {
            var low = SIMD3<Float>(repeating: .infinity), high = -low
            for vertex in vertices {
                let p = HullFracture.position(vertex)
                low = simd_min(low, p)
                high = simd_max(high, p)
            }
            return (low + high) * 0.5
        }

        mutating func finishPart(_ part: MeshPart, from start: Int) {
            guard vertices.count > start else { return }
            parts.append(MeshPart(start: start, count: vertices.count - start, texture: part.texture,
                                  normalTexture: part.normalTexture, normalScale: part.normalScale,
                                  metallicRoughnessTexture: part.metallicRoughnessTexture,
                                  occlusionTexture: part.occlusionTexture, occlusionStrength: part.occlusionStrength,
                                  emissiveTexture: part.emissiveTexture))
        }
    }

    private struct Edge: Hashable {
        let low: Int, high: Int
        init(_ a: Int, _ b: Int) { low = min(a, b); high = max(a, b) }
    }

    private struct Cut {
        let snap: Float
        var indices: [SIMD3<Int32>: Int] = [:]
        var points: [SIMD3<Float>] = []
        var neighbors: [[Int]] = []
        var edges: Set<Edge> = []

        mutating func index(for p: SIMD3<Float>) -> Int {
            let key = SIMD3<Int32>((p / snap).rounded(.toNearestOrEven))
            if let index = indices[key] { return index }
            let index = points.count
            indices[key] = index
            points.append(p)
            neighbors.append([])
            return index
        }

        mutating func add(_ a: SIMD3<Float>, _ b: SIMD3<Float>) {
            let i = index(for: a), j = index(for: b)
            guard i != j, edges.insert(Edge(i, j)).inserted else { return }
            neighbors[i].append(j)
            neighbors[j].append(i)
        }

        mutating func contours() -> [[SIMD3<Float>]] {
            // Start open seams at their ends. Imported kits can contain open plates and overlapping panels.
            let starts = points.indices.filter { neighbors[$0].count == 1 } + Array(points.indices)
            var contours: [[SIMD3<Float>]] = []
            for start in starts {
                while let first = neighbors[start].first(where: { edges.contains(Edge(start, $0)) }) {
                    edges.remove(Edge(start, first))
                    var path = [start, first]
                    var seen: Set<Int> = [start, first]
                    var tip = first
                    while let next = neighbors[tip].first(where: { edges.contains(Edge(tip, $0)) }) {
                        edges.remove(Edge(tip, next))
                        if !seen.insert(next).inserted { break }
                        path.append(next)
                        tip = next
                    }
                    if path.count >= 3 { contours.append(path.map { points[$0] }) }
                }
            }
            return contours
        }
    }

    static func split(_ mesh: GPUMesh) -> [Piece] {
        let vertices = mesh.vertexBuffer.contents().assumingMemoryBound(to: MeshVertex.self)
        let extent = mesh.halfExtents
        let normal = normalize(extent.x >= extent.z ? SIMD3<Float>(1, 0.19, 0.29) : SIMD3<Float>(0.24, 0.19, 1))
        var low = Float.infinity, high = -low
        for i in 0..<mesh.vertexCount {
            let d = dot(position(vertices[i]), normal)
            low = min(low, d)
            high = max(high, d)
        }
        let plane = low + (high - low) * 0.46
        let epsilon = max(1e-7, mesh.boundingRadius * 1e-6)
        var cut = Cut(snap: epsilon * 8)
        var aft = Piece(), bow = Piece()
        for part in mesh.parts {
            let aftStart = aft.vertices.count, bowStart = bow.vertices.count
            for i in stride(from: part.start, to: part.start + part.count, by: 3) {
                let a = vertices[i], b = vertices[i + 1], c = vertices[i + 2]
                let da = dot(position(a), normal) - plane
                let db = dot(position(b), normal) - plane
                let dc = dot(position(c), normal) - plane
                if max(da, db, dc) <= epsilon {
                    aft.vertices.append(contentsOf: [a, b, c])
                } else if min(da, db, dc) >= -epsilon {
                    bow.vertices.append(contentsOf: [a, b, c])
                } else {
                    var negative: [MeshVertex] = [], positive: [MeshVertex] = []
                    var crossings: [SIMD3<Float>] = []
                    for (v, w, dv, dw) in [(a, b, da, db), (b, c, db, dc), (c, a, dc, da)] {
                        if dv <= epsilon { negative.append(v) }
                        if dv >= -epsilon { positive.append(v) }
                        if abs(dv) <= epsilon { crossings.append(position(v)) }
                        if (dv < -epsilon && dw > epsilon) || (dv > epsilon && dw < -epsilon) {
                            let t = dv / (dv - dw)
                            let hit = MeshVertex(position: v.position + (w.position - v.position) * t,
                                                 normal: v.normal + (w.normal - v.normal) * t,
                                                 color: v.color + (w.color - v.color) * t,
                                                 extra: v.extra + (w.extra - v.extra) * t)
                            negative.append(hit)
                            positive.append(hit)
                            crossings.append(position(hit))
                        }
                    }
                    appendFan(negative, to: &aft.vertices)
                    appendFan(positive, to: &bow.vertices)
                    if crossings.count == 2 { cut.add(crossings[0], crossings[1]) }
                }
            }
            aft.finishPart(part, from: aftStart)
            bow.finishPart(part, from: bowStart)
        }
        guard !aft.vertices.isEmpty, !bow.vertices.isEmpty else { return [] }
        let contours = cut.contours()
        let recess = min(extent.y, min(extent.x, extent.z)) * 0.12
        cap(contours, facing: normal, recess: recess, piece: &aft)
        cap(contours, facing: -normal, recess: recess, piece: &bow)
        return [aft, bow]
    }

    private static func position(_ v: MeshVertex) -> SIMD3<Float> {
        SIMD3(v.position.x, v.position.y, v.position.z)
    }

    private static func appendFan(_ polygon: [MeshVertex], to vertices: inout [MeshVertex]) {
        guard polygon.count >= 3 else { return }
        for i in 1..<(polygon.count - 1) {
            vertices.append(contentsOf: [polygon[0], polygon[i], polygon[i + 1]])
        }
    }

    private static func cap(_ contours: [[SIMD3<Float>]], facing: SIMD3<Float>, recess: Float, piece: inout Piece) {
        let start = piece.vertices.count
        for loop in contours {
            let center = loop.reduce(.zero, +) / Float(loop.count) - facing * recess
            for i in loop.indices {
                let a = loop[i], b = loop[(i + 1) % loop.count]
                let crossProduct = cross(a - center, b - center)
                guard length_squared(crossProduct) > 1e-14 else { continue }
                let front = dot(crossProduct, facing) >= 0
                let normal = normalize(front ? crossProduct : -crossProduct)
                let shade: Float = i.isMultiple(of: 3) ? 0.23 : 0.105
                for p in [center, front ? a : b, front ? b : a] {
                    piece.vertices.append(MeshVertex(position: SIMD4(p, 0), normal: SIMD4(normal, 0),
                                                     color: SIMD4(shade, shade * 0.76, shade * 0.64, 0.78)))
                }
            }
        }
        piece.finishPart(MeshPart(start: 0, count: 0, texture: nil, normalTexture: nil, normalScale: 0), from: start)
    }
}
