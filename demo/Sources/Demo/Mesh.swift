import Metal
import MetalKit

/// The living room's meshes from demo/living_room.py, drawn in place of the voxels. The voxels still light them.
final class RoomMesh {
    struct Draw {
        var piece: Int32  // the box it moves with, plus 1, or 0 for the fixed room
        var first: Int, count: Int
        var texture: MTLTexture?
        var color: SIMD3<Float>
        var emit: SIMD3<Float>?
        var cutout: Bool
        /// For the room's walls, floor and ceiling: the axis, the inward direction and the inner face.
        /// A wall is hidden while the camera is outside it, which cuts the room away like a dollhouse.
        var wall: (axis: Int, sign: Float, plane: Float)?
    }

    let vertices: MTLBuffer
    let draws: [Draw]
    let blank: MTLTexture  // bound for untextured draws, since the shader's texture argument must have one

    init(device: MTLDevice, prefix: String) throws {
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: prefix + ".json"))) as! [String: Any]
        let data = try Data(contentsOf: URL(fileURLWithPath: prefix + "_mesh.bin"))
        vertices = data.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: data.count)! }
        let loader = MTKTextureLoader(device: device)
        var textures: [String: MTLTexture] = [:]
        let v3 = { (a: Any?) in SIMD3<Float>((a as! [Double]).map { Float($0) }) }
        draws = try (meta["draws"] as! [[String: Any]]).map { d in
            let path = d["texture"] as! String
            if !path.isEmpty && textures[path] == nil {
                // The PNGs hold sRGB colors, so sampling them gives linear albedo.
                textures[path] = try loader.newTexture(URL: URL(fileURLWithPath: path), options: [
                    .SRGB: true, .generateMipmaps: true, .textureStorageMode: MTLStorageMode.private.rawValue])
            }
            let wall = (d["wall"] as? [String: Any]).map {
                (axis: $0["axis"] as! Int, sign: Float($0["sign"] as! Double), plane: Float($0["plane"] as! Double))
            }
            return Draw(piece: Int32(d["piece"] as! Int), first: d["first"] as! Int, count: d["count"] as! Int,
                        texture: path.isEmpty ? nil : textures[path], color: v3(d["color"]),
                        emit: d["emit"] is NSNull ? nil : v3(d["emit"]), cutout: d["cutout"] as! Bool, wall: wall)
        }
        let t = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false)
        blank = device.makeTexture(descriptor: t)!
    }
}

/// Must match DrawArgs in Shaders.swift.
struct DrawArgs {
    var color = SIMD4<Float>(), emit = SIMD4<Float>(), offset = SIMD4<Float>()
    var textured: Int32 = 0, cutout: Int32 = 0, piece: Int32 = 0, pad: Int32 = 0
}
