import Metal
import MetalKit
import simd

/// Orbit camera around a target point, in voxel units.
struct Camera {
    var target: SIMD3<Float>
    var yaw: Float = 0.6
    var pitch: Float = 0.5
    var distance: Float
    var fovY: Float = 50 * .pi / 180

    var eye: SIMD3<Float> {
        target + distance * SIMD3(cos(pitch) * sin(yaw), sin(pitch), -cos(pitch) * cos(yaw))
    }

    /// forward, right and up, for building each pixel's ray.
    var basis: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) {
        let f = simd_normalize(target - eye)
        let r = simd_normalize(simd_cross(f, [0, 1, 0]))
        return (f, r, simd_cross(r, f))
    }
}

/// Must match Uniforms in Shaders.swift: each float3 takes 16 bytes, with the float after it in the padding.
struct Uniforms {
    var eye: SIMD3<Float>, n: Float
    var forward: SIMD3<Float>, tanHalfFov: Float
    var right: SIMD3<Float>, aspect: Float
    var up: SIMD3<Float>, scale: Float
    var mode: Int32 = 0, lit: Int32 = 0
    var mlp: (Int32, Int32, Int32, Int32, Int32, Int32) = (0, 0, 0, 0, 0, 0)
    var selLo = SIMD4<Float>(-1, -1, -1, 0), selHi = SIMD4<Float>(-1, -1, -1, 0)  // the selected box, in voxels
    init(_ c: Camera, n: Int, aspect: Float, scale: Float) {
        let (f, r, u) = c.basis
        eye = c.eye; self.n = Float(n); forward = f; tanHalfFov = tan(c.fovY / 2); right = r; self.aspect = aspect; up = u
        self.scale = scale
    }
}

/// The trained weights from demo/export.py: every tensor as float32 in one buffer, found by name.
struct Weights {
    let buffer: MTLBuffer
    let floats: [Float]
    let offsets: [String: Int]
    let shapes: [String: [Int]]
    let level0: String

    init(device: MTLDevice, prefix: String) throws {
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: prefix + ".json"))) as! [String: Any]
        let tensors = meta["tensors"] as! [String: [String: Any]]
        offsets = tensors.mapValues { $0["offset"] as! Int }
        shapes = tensors.mapValues { $0["shape"] as! [Int] }
        level0 = meta["level0"] as! String
        let data = try Data(contentsOf: URL(fileURLWithPath: prefix + ".bin"))
        floats = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        buffer = device.makeBuffer(bytes: floats, length: floats.count * 4)!
    }

    var mlpOffsets: (Int32, Int32, Int32, Int32, Int32, Int32) {
        let o = { (k: String) in Int32(self.offsets[k]!) }
        return (o("mlp.0.weight"), o("mlp.0.bias"), o("mlp.2.weight"), o("mlp.2.bias"), o("mlp.4.weight"), o("mlp.4.bias"))
    }
}

final class Renderer: NSObject, MTKViewDelegate {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let pipeline: MTLRenderPipelineState
    let floatPipeline: MTLRenderPipelineState  // the same shader into float targets, for the dump modes
    var scene: Scene
    var weights: Weights?
    /// 16 textures: 4 levels of 16 features, 4 per RGBA texture. Empty until features are loaded or computed.
    var features: [MTLTexture] = []
    var scale: Float = 1
    var encoder: Encoder?
    var encoderMs: Double = 0
    var selected: Int?
    var camera: Camera
    var albedo: MTLTexture!
    var emission: MTLTexture!
    var gpuMs: Double = 0
    var frameMs: Double = 0
    private var lastFrame: CFTimeInterval = 0

    init(device: MTLDevice, scene: Scene, pixelFormat: MTLPixelFormat = .bgra8Unorm) throws {
        self.device = device
        queue = device.makeCommandQueue()!
        let lib = try device.makeLibrary(source: shaderSource, options: nil)
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = lib.makeFunction(name: "fullscreen")
        desc.fragmentFunction = lib.makeFunction(name: "shade")
        desc.colorAttachments[0].pixelFormat = pixelFormat
        pipeline = try device.makeRenderPipelineState(descriptor: desc)
        desc.colorAttachments[0].pixelFormat = .rgba32Float
        floatPipeline = try device.makeRenderPipelineState(descriptor: desc)
        self.scene = scene
        let n = Float(scene.n)
        camera = Camera(target: [n / 2, n / 3, n / 2], distance: 2.0 * n)
        super.init()
        upload()
    }

    /// Voxelize the scene and copy its grids into 3D textures. Runs only when the scene changes.
    func upload() {
        let n = scene.n
        let (e, a) = scene.voxelize()
        func texture(_ data: [SIMD4<Float>]) -> MTLTexture {
            let d = MTLTextureDescriptor()
            d.textureType = .type3D
            d.pixelFormat = .rgba32Float
            d.width = n; d.height = n; d.depth = n
            d.usage = [.shaderRead]
            let t = device.makeTexture(descriptor: d)!
            data.withUnsafeBytes {
                t.replace(region: MTLRegionMake3D(0, 0, 0, n, n, n), mipmapLevel: 0, slice: 0,
                          withBytes: $0.baseAddress!, bytesPerRow: n * 16, bytesPerImage: n * n * 16)
            }
            return t
        }
        albedo = texture(a)
        emission = texture(e)
        // With weights and no features from PyTorch, the conv net runs here on the GPU.
        guard let w = weights, !featuresFromFile else { return }
        if encoder?.n != n { encoder = try! Encoder(device: device, queue: queue, weights: w, n: n) }
        if features.count != 16 {
            features = (0..<16).map { i in
                let size = n >> (i / 4)
                return featureTexture(size: size, texels: [Float16](repeating: 0, count: size * size * size * 4))
            }
        }
        scale = e.map { max($0.x, $0.y, $0.z) }.max()!
        encoderMs = encoder!.run(emission: e, albedo: a, scale: scale, into: features)
    }

    var featuresFromFile = false
    var lastGpuMs: Double = 0

    /// Feature volumes computed by PyTorch, from demo/export.py features: each level as [z][y][x][16] float32.
    func loadFeatures(prefix: String) throws {
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: prefix + ".json"))) as! [String: Any]
        let data = try Data(contentsOf: URL(fileURLWithPath: prefix + ".bin"))
        let all = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        scale = Float(meta["scale"] as! Double)
        featuresFromFile = true
        features = []
        var at = 0
        for size in meta["sizes"] as! [Int] {
            let count = size * size * size
            for group in 0..<4 {
                var texels = [Float16](repeating: 0, count: count * 4)
                for v in 0..<count { for c in 0..<4 { texels[v * 4 + c] = Float16(all[at + v * 16 + group * 4 + c]) } }
                features.append(featureTexture(size: size, texels: texels))
            }
            at += count * 16
        }
    }

    func featureTexture(size: Int, texels: [Float16]) -> MTLTexture {
        let d = MTLTextureDescriptor()
        d.textureType = .type3D
        d.pixelFormat = .rgba16Float
        d.width = size; d.height = size; d.depth = size
        d.usage = [.shaderRead, .shaderWrite]
        let t = device.makeTexture(descriptor: d)!
        texels.withUnsafeBytes {
            t.replace(region: MTLRegionMake3D(0, 0, 0, size, size, size), mipmapLevel: 0, slice: 0,
                      withBytes: $0.baseAddress!, bytesPerRow: size * 8, bytesPerImage: size * size * 8)
        }
        return t
    }

    func encode(_ cb: MTLCommandBuffer, pass: MTLRenderPassDescriptor, size: CGSize, mode: Int32 = 0) {
        var u = Uniforms(camera, n: scene.n, aspect: Float(size.width / size.height), scale: scale)
        u.mode = mode
        if let i = selected {
            let b = scene.boxes[i]
            u.selLo = SIMD4(SIMD3<Float>(b.lo), 0)
            u.selHi = SIMD4(SIMD3<Float>(b.hi), 0)
        }
        let lit = weights != nil && features.count == 16
        u.lit = lit ? 1 : 0
        if let w = weights { u.mlp = w.mlpOffsets }
        let enc = cb.makeRenderCommandEncoder(descriptor: pass)!
        enc.setRenderPipelineState(mode == 0 && pass.colorAttachments[0].texture?.pixelFormat != .rgba32Float ? pipeline : floatPipeline)
        enc.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
        enc.setFragmentBuffer(weights?.buffer ?? device.makeBuffer(length: 16), offset: 0, index: 1)
        if lit { enc.setFragmentTextures(features, range: 2..<18) }
        enc.setFragmentTexture(albedo, index: 0)
        enc.setFragmentTexture(emission, index: 1)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    /// The ray through a point in normalized screen coordinates, from -1 to 1 with y up, as the shader builds it.
    func ray(_ uv: SIMD2<Float>, aspect: Float) -> (SIMD3<Float>, SIMD3<Float>) {
        let (f, r, u) = camera.basis
        let t = tan(camera.fovY / 2)
        return (camera.eye, simd_normalize(f + uv.x * t * aspect * r + uv.y * t * u))
    }

    /// The nearest box the ray hits, and where along the ray. Walls aren't boxes, so they never get picked.
    func pick(_ o: SIMD3<Float>, _ d: SIMD3<Float>) -> (Int, Float)? {
        var best: (Int, Float)?
        for (i, b) in scene.boxes.enumerated() {
            let t0 = (SIMD3<Float>(b.lo) - o) / d, t1 = (SIMD3<Float>(b.hi) - o) / d
            let tin = simd_reduce_max(simd_min(t0, t1)), tout = simd_reduce_min(simd_max(t0, t1))
            if tin <= tout && tout > 0 && tin < (best?.1 ?? .infinity) { best = (i, tin) }
        }
        return best
    }

    func draw(in view: MTKView) {
        guard let pass = view.currentRenderPassDescriptor, let drawable = view.currentDrawable else { return }
        let now = CACurrentMediaTime()
        if lastFrame > 0 { frameMs = 0.9 * frameMs + 0.1 * (now - lastFrame) * 1e3 }
        lastFrame = now
        let cb = queue.makeCommandBuffer()!
        encode(cb, pass: pass, size: view.drawableSize)
        cb.addCompletedHandler { [weak self] cb in
            let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1e3
            DispatchQueue.main.async { self.map { $0.gpuMs = 0.9 * $0.gpuMs + 0.1 * ms } }
        }
        cb.present(drawable)
        cb.commit()
    }

    func offscreen(_ format: MTLPixelFormat, width: Int, height: Int, mode: Int32) -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
        d.usage = [.renderTarget]
        d.storageMode = .shared
        let t = device.makeTexture(descriptor: d)!
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = t
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        let cb = queue.makeCommandBuffer()!
        encode(cb, pass: pass, size: CGSize(width: width, height: height), mode: mode)
        cb.commit()
        cb.waitUntilCompleted()
        lastGpuMs = (cb.gpuEndTime - cb.gpuStartTime) * 1e3
        return t
    }

    /// One frame into an offscreen texture, as RGBA bytes, for --snapshot.
    func snapshot(width: Int, height: Int) -> [UInt8] {
        let t = offscreen(.bgra8Unorm, width: width, height: height, mode: 0)
        var bgra = [UInt8](repeating: 0, count: width * height * 4)
        t.getBytes(&bgra, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        for i in stride(from: 0, to: bgra.count, by: 4) { bgra.swapAt(i, i + 2) }
        return bgra
    }

    /// One frame of a dump mode as float32 RGBA per pixel: 1 for hit points, 2 for irradiance.
    func dump(mode: Int32, width: Int, height: Int) -> [Float] {
        let t = offscreen(.rgba32Float, width: width, height: height, mode: mode)
        var out = [Float](repeating: 0, count: width * height * 4)
        t.getBytes(&out, bytesPerRow: width * 16, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        return out
    }
}
