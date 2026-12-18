import Foundation
import simd

/// A box of voxels, from lo up to but not including hi, in voxel units at the room's size.
struct Box {
    var lo: SIMD3<Int32>
    var hi: SIMD3<Int32>
    var albedo: SIMD3<Float>
    var emission: SIMD3<Float> = .zero
    /// Where the box's voxel sprite starts in Scene.sprites, in voxels, or -1 for a plain box of one material.
    var sprite: Int32 = -1
    var isLight: Bool { emission != .zero }
}

/// A closed voxel room, as procgen.py makes them: a 1-voxel shell, then blockers and lights inside.
/// The model reads emission, density and albedo grids, so the scene is kept as boxes and voxelized on change.
struct Scene {
    var n: Int
    var boxes: [Box]
    /// A loaded room's grids without its movable pieces, as emission and albedo per voxel with x fastest.
    /// Empty for the starter room, whose shell is painted from the colors below.
    var baseEmission: [SIMD4<Float>] = []
    var baseAlbedo: [SIMD4<Float>] = []
    /// Every sprite box's voxels, as (albedo, emission) pairs, x fastest. Albedo's alpha 0 marks an empty voxel.
    var sprites: [SIMD4<Float>] = []
    /// Where a drag may move a box, in voxels: the room inside its shell, on x and z.
    var bounds: (lo: SIMD3<Int32>, hi: SIMD3<Int32>)
    var hasBase: Bool { !baseAlbedo.isEmpty }
    /// Each box's position when loaded. A loaded room's meshes move by how far their box has moved since.
    var origins: [SIMD3<Int32>] = []
    /// The loaded room's file prefix, whose meshes the app draws in place of the voxels.
    var meshPrefix: String?

    init(n: Int, boxes: [Box]) {
        self.n = n
        self.boxes = boxes
        bounds = (SIMD3(repeating: 1), SIMD3(repeating: Int32(n - 1)))
    }

    /// A room from demo/living_room.py: the base grid, then each movable piece as a box with a voxel sprite.
    static func load(prefix: String) throws -> Scene {
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: prefix + ".json"))) as! [String: Any]
        let data = try Data(contentsOf: URL(fileURLWithPath: prefix + ".bin"))
        let all = data.withUnsafeBytes { Array($0.bindMemory(to: SIMD4<Float>.self)) }
        let n = meta["n"] as! Int, m = n * n * n
        let v3 = { (a: Any?) in SIMD3<Int32>((a as! [Int]).map { Int32($0) }) }
        var scene = Scene(n: n, boxes: (meta["pieces"] as! [[String: Any]]).map { p in
            let lo = v3(p["lo"])
            return Box(lo: lo, hi: lo &+ v3(p["size"]), albedo: .zero, sprite: Int32(p["offset"] as! Int))
        })
        scene.baseEmission = Array(all[0..<m])
        scene.baseAlbedo = Array(all[m..<2 * m])
        scene.sprites = Array(all[(2 * m)...])
        scene.origins = scene.boxes.map(\.lo)
        scene.meshPrefix = prefix
        // A piece may sit one voxel into the shell, as the shelves sit against the front wall.
        let room = meta["room"] as! [String: Any]
        scene.bounds = (v3(room["lo"]) &- 1, v3(room["hi"]) &+ 1)
        return scene
    }
    static let wall = SIMD3<Float>(0.6, 0.6, 0.62)
    static let floor = SIMD3<Float>(0.5, 0.5, 0.52)
    static let ceiling = SIMD3<Float>(0.75, 0.75, 0.75)

    /// The starting room. Positions are written for 32^3 and mapped onto the room's interior at size n.
    static func starter(n: Int) -> Scene {
        // The shell stays one voxel thick at every size, so positions scale across the interior, not the grid.
        // Voxel 1 stays on the floor, and 31, the 32^3 ceiling, lands on n - 1, the ceiling here.
        // A plain doubling at 64^3 would lift a box off the floor by a voxel and stop a pillar short of the ceiling.
        func map(_ c: SIMD3<Int32>) -> SIMD3<Int32> {
            let f = Float(n - 2) / 30
            return c.indices.reduce(into: c) { out, i in
                out[i] = min(Int32(n), Int32((1 + Float(c[i] - 1) * f).rounded()))
            }
        }
        func b(_ lo: SIMD3<Int32>, _ hi: SIMD3<Int32>, _ a: SIMD3<Float>, _ e: SIMD3<Float> = .zero) -> Box {
            Box(lo: map(lo), hi: map(hi), albedo: a, emission: e)
        }
        return Scene(n: n, boxes: [
            b([4, 1, 14], [10, 12, 19], [0.55, 0.5, 0.45]),
            b([18, 1, 20], [26, 6, 27], [0.7, 0.2, 0.15]),
            b([12, 1, 9], [13, 10, 16], [0.2, 0.45, 0.7]),  // a thin plate
            b([23, 1, 8], [26, 31, 11], [0.7, 0.7, 0.7], [3.0, 2.1, 1.2]),  // a warm pillar light
            b([12, 31, 22], [20, 32, 28], [0.7, 0.7, 0.7], [1.2, 1.6, 3.0]),  // a cool ceiling panel
        ])
    }

    /// Emission, sigma and albedo grids, indexed [x, y, z] with x fastest, as RGBA so they fit 3D textures.
    /// Sigma is 50 (SOLID in scene.py) for opaque voxels and 0 for air. Later boxes paint over earlier ones.
    /// Emission's w is the box that painted the voxel plus 1, or 0, as the GPU stamp writes it.
    func voxelize() -> (emission: [SIMD4<Float>], albedo: [SIMD4<Float>]) {
        var emission = hasBase ? baseEmission : [SIMD4<Float>](repeating: .zero, count: n * n * n)
        var albedo = hasBase ? baseAlbedo : [SIMD4<Float>](repeating: .zero, count: n * n * n)
        func paint(_ lo: SIMD3<Int>, _ hi: SIMD3<Int>, _ a: SIMD3<Float>, _ e: SIMD3<Float>, _ owner: Float = 0) {
            for z in max(lo.z, 0)..<min(hi.z, n) {
                for y in max(lo.y, 0)..<min(hi.y, n) {
                    for x in max(lo.x, 0)..<min(hi.x, n) {
                        let i = (z * n + y) * n + x
                        albedo[i] = SIMD4(a, 1)
                        emission[i] = SIMD4(e, owner)
                    }
                }
            }
        }
        if !hasBase {
            // The shell: walls on x and z, floor at y = 0 and ceiling at y = n - 1.
            paint([0, 0, 0], [1, n, n], Scene.wall, .zero)
            paint([n - 1, 0, 0], [n, n, n], Scene.wall, .zero)
            paint([0, 0, 0], [n, n, 1], Scene.wall, .zero)
            paint([0, 0, n - 1], [n, n, n], Scene.wall, .zero)
            paint([0, 0, 0], [n, 1, n], Scene.floor, .zero)
            paint([0, n - 1, 0], [n, n, n], Scene.ceiling, .zero)
        }
        for (k, b) in boxes.enumerated() where b.sprite < 0 {
            paint(SIMD3<Int>(truncatingIfNeeded: b.lo), SIMD3<Int>(truncatingIfNeeded: b.hi), b.albedo, b.emission, Float(k + 1))
        }
        // Sprite boxes paint only their solid voxels. Box order is kept only among plain boxes and among sprites,
        // which is enough here, since a room has one kind or the other.
        for (k, b) in boxes.enumerated() where b.sprite >= 0 {
            let lo = SIMD3<Int>(truncatingIfNeeded: b.lo), size = SIMD3<Int>(truncatingIfNeeded: b.hi &- b.lo)
            for z in 0..<size.z { for y in 0..<size.y { for x in 0..<size.x {
                let s = Int(b.sprite) + (z * size.y + y) * size.x + x
                let p = lo &+ SIMD3(x, y, z)
                guard sprites[2 * s].w > 0, all(p .>= 0), all(p .< n) else { continue }
                let i = (p.z * n + p.y) * n + p.x
                albedo[i] = sprites[2 * s]
                emission[i] = SIMD4(sprites[2 * s + 1].x, sprites[2 * s + 1].y, sprites[2 * s + 1].z, Float(k + 1))
            } } }
        }
        return (emission, albedo)
    }
}
