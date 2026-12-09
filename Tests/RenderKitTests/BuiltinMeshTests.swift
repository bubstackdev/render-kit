import Metal
import simd
import Testing
@testable import RenderKit

struct BuiltinMeshTests {
    @MainActor @Test func hullRayChoosesFrontSurfaceOverInteriorTriangles() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let library = MeshLibrary(device: device)
        let points: [SIMD3<Float>] = [
            SIMD3(-1, 0, -1), SIMD3(1, 0, -1), SIMD3(0, 0, 1),
            SIMD3(-1, 1, -1), SIMD3(1, 1, -1), SIMD3(0, 1, 1),
        ]
        let id = library.register("test:hull", points.map {
            MeshVertex(position: SIMD4($0, 0), normal: SIMD4(0, 1, 0, 0))
        })
        let mesh = library.meshes[Int(id)]
        let hit = try #require(mesh.hullSurface(from: SIMD3(0, 3, 0), toward: SIMD3(0, -1, 0)))
        #expect(hit.position == SIMD3(0, 1, 0))
        #expect(hit.normal == SIMD3(0, 1, 0))
        #expect(mesh.hullSurface(from: SIMD3(2, 3, 0), toward: SIMD3(0, -1, 0)) == nil)
    }

    static var ships: [(String, () -> [MeshVertex])] { [
        ("builtin:battleship", BuiltinMeshes.battleship), ("builtin:carrier", BuiltinMeshes.carrier),
        ("builtin:command", BuiltinMeshes.command), ("builtin:fighter", BuiltinMeshes.fighter),
        ("builtin:strikecraft", BuiltinMeshes.strikecraft),
    ] }

    /// Station families, Epoch I to III.
    static var stationFamilies: [[(String, () -> [MeshVertex])]] { [
        [("builtin:starbase", BuiltinMeshes.starbase), ("builtin:starbase_ii", BuiltinMeshes.starbaseII),
         ("builtin:starbase_iii", BuiltinMeshes.starbaseIII)],
        [("builtin:refinery", BuiltinMeshes.refinery), ("builtin:refinery_ii", BuiltinMeshes.refineryII),
         ("builtin:refinery_iii", BuiltinMeshes.refineryIII)],
        [("builtin:yard", BuiltinMeshes.yard), ("builtin:yard_ii", BuiltinMeshes.yardII),
         ("builtin:yard_iii", BuiltinMeshes.yardIII)],
        [("builtin:outpost", BuiltinMeshes.outpost), ("builtin:outpost_ii", BuiltinMeshes.outpostII),
         ("builtin:outpost_iii", BuiltinMeshes.outpostIII)],
        [("builtin:turret", BuiltinMeshes.turret), ("builtin:turret_ii", BuiltinMeshes.turretII),
         ("builtin:turret_iii", BuiltinMeshes.turretIII)],
    ] }

    /// Station meshes are whole finite triangles straddling the origin, faction-trimmed (not
    /// faction-painted all over) and lit.
    @Test func stationMeshesAreWellFormed() {
        for (name, build) in Self.stationFamilies.flatMap({ $0 }) {
            let v = build()
            #expect(!v.isEmpty && v.count % 3 == 0, "\(name)")
            let points = v.map { SIMD3($0.position.x, $0.position.y, $0.position.z) }
            #expect(points.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }, "\(name)")
            #expect(v.allSatisfy { $0.normal.x.isFinite && abs(length(SIMD3($0.normal.x, $0.normal.y, $0.normal.z)) - 1) < 1e-3 },
                    "\(name) has bad normals")
            #expect(points.map(\.x).max()! > 0.5 && points.map(\.x).min()! < -0.4, "\(name)")
            #expect(points.map(\.z).max()! > 0.4 && points.map(\.z).min()! < -0.4, "\(name)")
            #expect(points.map(\.y).max()! > 0.2 && points.map(\.y).min()! < 0, "\(name)")
            let accented = v.filter { $0.position.w > 0.5 }.count
            #expect(accented > 0 && accented < v.count / 2, "\(name) accent covers \(accented) of \(v.count) vertices")
            #expect(v.contains { $0.normal.w > 0.5 }, "\(name) has no lights")
        }
    }

    /// Later epochs grow the same station: a modest increase in size, more surface and more lit area,
    /// within a few times the Epoch I triangle count.
    @Test func stationEpochsGrowWithinBounds() {
        func radius(_ v: [MeshVertex]) -> Float { v.map { length(SIMD3($0.position.x, $0.position.y, $0.position.z)) }.max() ?? 0 }
        /// Surface area of the triangles passing `include` (on the first vertex).
        func area(_ v: [MeshVertex], _ include: (MeshVertex) -> Bool = { _ in true }) -> Float {
            stride(from: 0, to: v.count, by: 3).reduce(0) { sum, i in
                guard include(v[i]) else { return sum }
                let p = (i..<i + 3).map { SIMD3(v[$0].position.x, v[$0].position.y, v[$0].position.z) }
                return sum + length(cross(p[1] - p[0], p[2] - p[0])) / 2
            }
        }
        func lights(_ v: [MeshVertex]) -> Float { area(v) { $0.normal.w > 0.5 } }
        for family in Self.stationFamilies {
            let meshes = family.map { $0.1() }
            let names = family.map(\.0)
            let radii = meshes.map(radius)
            #expect(radii[0] < 1.25, "\(names[0]) radius \(radii[0])")
            #expect(radii[1] >= radii[0] - 0.05 && radii[1] < max(1.15, radii[0] + 0.03), "\(names[1]) radius \(radii[1])")
            #expect(radii[2] >= radii[1] - 0.05 && radii[2] < 1.3, "\(names[2]) radius \(radii[2])")
            for e in 1...2 {
                #expect(area(meshes[e]) > area(meshes[e - 1]) * 1.1, "\(names[e]) is not more built up than the epoch before")
                #expect(lights(meshes[e]) > lights(meshes[e - 1]) * 1.1, "\(names[e]) has no more lights than the epoch before")
                #expect(meshes[e].count <= meshes[0].count * 5, "\(names[e]) has \(meshes[e].count / 3) triangles")
            }
        }
    }

    @MainActor @Test func meshLibraryRegistersStationEpochs() {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let library = MeshLibrary(device: device)
        let fallback = library.id(for: "builtin:wedge")
        let names = Self.stationFamilies.flatMap { $0.map(\.0) }
        let ids = Set(names.map { library.id(for: $0) })
        #expect(!ids.contains(fallback))
        #expect(ids.count == names.count)
    }

    /// Placeholder ships are whole triangles, unit scale, nose at +X, with faction accent and lit drives.
    @Test func shipPlaceholdersAreWellFormed() {
        for (name, build) in Self.ships {
            let v = build()
            #expect(!v.isEmpty && v.count % 3 == 0, "\(name)")
            let points = v.map { SIMD3($0.position.x, $0.position.y, $0.position.z) }
            #expect(points.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }, "\(name)")
            let radius = points.map(length).max() ?? 0
            #expect(radius > 0.8 && radius < 1.25, "\(name) radius \(radius)")
            // Bow at +X: the most forward geometry is at least as far out as the stern.
            let maxX = points.map(\.x).max()!, minX = points.map(\.x).min()!
            #expect(maxX > 0.8 && minX < -0.8, "\(name)")
            #expect(v.contains { $0.position.w > 0.5 }, "\(name) has no faction accent")
            #expect(v.contains { $0.normal.w > 0.5 && $0.position.x < -0.7 }, "\(name) has no aft drive glow")
            // Port/starboard symmetry is not required (the carrier's island), but the hull straddles z = 0.
            #expect(points.map(\.z).max()! > 0.1 && points.map(\.z).min()! < -0.1, "\(name)")
        }
    }

    @MainActor @Test func meshLibraryRegistersShipPlaceholders() {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let library = MeshLibrary(device: device)
        let fallback = library.id(for: "builtin:wedge")
        var ids = Set<Int32>()
        for (name, _) in Self.ships {
            let id = library.id(for: name)
            #expect(id != fallback, "\(name) fell back to the placeholder")
            ids.insert(id)
        }
        #expect(ids.count == Self.ships.count)
    }
}
