import simd

/// A box of voxels, from lo up to but not including hi, in voxel units at the room's size.
struct Box {
    var lo: SIMD3<Int32>
    var hi: SIMD3<Int32>
    var albedo: SIMD3<Float>
    var emission: SIMD3<Float> = .zero
    var isLight: Bool { emission != .zero }
}

/// A closed voxel room, as procgen.py makes them: a 1-voxel shell, then blockers and lights inside.
/// The model reads emission, density and albedo grids, so the scene is kept as boxes and voxelized on change.
struct Scene {
    var n: Int
    var boxes: [Box]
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
    func voxelize() -> (emission: [SIMD4<Float>], albedo: [SIMD4<Float>]) {
        var emission = [SIMD4<Float>](repeating: .zero, count: n * n * n)
        var albedo = [SIMD4<Float>](repeating: .zero, count: n * n * n)
        func paint(_ lo: SIMD3<Int>, _ hi: SIMD3<Int>, _ a: SIMD3<Float>, _ e: SIMD3<Float>) {
            for z in max(lo.z, 0)..<min(hi.z, n) {
                for y in max(lo.y, 0)..<min(hi.y, n) {
                    for x in max(lo.x, 0)..<min(hi.x, n) {
                        let i = (z * n + y) * n + x
                        albedo[i] = SIMD4(a, 1)
                        emission[i] = SIMD4(e, 0)
                    }
                }
            }
        }
        // The shell: walls on x and z, floor at y = 0 and ceiling at y = n - 1.
        paint([0, 0, 0], [1, n, n], Scene.wall, .zero)
        paint([n - 1, 0, 0], [n, n, n], Scene.wall, .zero)
        paint([0, 0, 0], [n, n, 1], Scene.wall, .zero)
        paint([0, 0, n - 1], [n, n, n], Scene.wall, .zero)
        paint([0, 0, 0], [n, 1, n], Scene.floor, .zero)
        paint([0, n - 1, 0], [n, n, n], Scene.ceiling, .zero)
        for b in boxes {
            paint(SIMD3<Int>(truncatingIfNeeded: b.lo), SIMD3<Int>(truncatingIfNeeded: b.hi), b.albedo, b.emission)
        }
        return (emission, albedo)
    }
}
