import Metal
import MetalPerformanceShadersGraph
import MetalKit
import simd

/// Orbit camera around a target point, in voxel units.
struct Camera {
    var target: SIMD3<Float>
    var yaw: Float = 0.6
    var pitch: Float = 0.5
    var distance: Float
    var fovY: Float = 50 * .pi / 180
    /// A fixed eye that looks along +z with +x to the right and +y up, as reference.camera_hits' view does, for
    /// --camera. That view is the orbit's mirror image (its right is f × y), which only works because the mesh
    /// pass culls no faces.
    var pinhole: SIMD3<Float>?

    var eye: SIMD3<Float> {
        pinhole ?? target + distance * SIMD3(cos(pitch) * sin(yaw), sin(pitch), -cos(pitch) * cos(yaw))
    }

    /// forward, right and up, for building each pixel's ray.
    var basis: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) {
        if pinhole != nil { return ([0, 0, 1], [1, 0, 0], [0, 1, 0]) }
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
    var perChannel: Int32 = 0, far: Int32 = 0, inputs: Int32 = 70, rays: Int32 = 16
    var directRays: Int32 = 4, faces: Int32 = 0, seed: Int32 = 0, contact: Int32 = 0
    var fine: Int32 = 0, history: Int32 = 0, sunHits: Int32 = 1, lights: Int32 = 0
    var sel = SIMD4<Float>(0, 1, 0, 0)  // x: the selected box's index plus 1, or 0 for none; y: exposure multiplier
    var prevEye = SIMD4<Float>(), prevForward = SIMD4<Float>(), prevRight = SIMD4<Float>(), prevUp = SIMD4<Float>()
    var moveLo = SIMD4<Float>(), moveHi = SIMD4<Float>(), light = SIMD4<Float>(0, 0, 0, -1)
    var sun = SIMD4<Float>(), sunE = SIMD4<Float>(), shadow = SIMD4<Float>()
    var roomLo = SIMD4<Float>(), roomHi = SIMD4<Float>()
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
    /// "joint" for train_decoder.Decoder, "perchannel" for PerChannel. Files from before the per-channel model are joint.
    let arch: String
    let channelStart: Int
    /// "full" for a model that gives all the irradiance, "far" for one trained with --target far, whose
    /// lighting the app completes by tracing. Files from before the far-field target are full. "indirect" for one
    /// trained with --target indirect: the app traces every light's direct light, and the model gives only the far
    /// field's indirect light F, read from the glow of the directly lit voxels. See notes/indirect-only.md.
    let target: String
    var traced: Bool { target != "full" }
    /// true for a model trained on sun rooms (--sun-rooms). Its scale counts the sun, and its bounce field holds
    /// the sun's bounce, so the near-field hits leave it out. Files from before the sun rooms are false.
    let sun: Bool
    /// The MLP's inputs: with the 3 offset inputs of older checkpoints, or without them.
    var inputs: Int { shapes["mlp.0.weight"]![1] }

    init(device: MTLDevice, prefix: String) throws {
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: prefix + ".json"))) as! [String: Any]
        let tensors = meta["tensors"] as! [String: [String: Any]]
        offsets = tensors.mapValues { $0["offset"] as! Int }
        shapes = tensors.mapValues { $0["shape"] as! [Int] }
        level0 = meta["level0"] as! String
        arch = meta["arch"] as? String ?? "joint"
        channelStart = meta["channel_start"] as? Int ?? 1
        target = meta["target"] as? String ?? "full"
        sun = meta["sun"] as? Bool ?? false
        // The shaders bind 16 feature textures. Starting the channel trunk at level 2 fills exactly 16: two each
        // for the shared levels 0 and 1, and two per channel for levels 2 and 3.
        // shortcut: per-channel models with channel start 2 only. Another start needs a different texture layout.
        precondition(arch == "joint" || channelStart == 2, "the demo runs per-channel models with --channel-start 2 only")
        let data = try Data(contentsOf: URL(fileURLWithPath: prefix + ".bin"))
        floats = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        // Only the MLP's tensors go to the GPU as a buffer, small enough (35 KB) for the constant address space.
        // Every pixel reads the same weight at the same time, which constant memory serves far faster than device memory.
        var mlp: [Float] = [], at: [Int32] = []
        for k in Weights.mlpNames {
            at.append(Int32(mlp.count))
            let o = offsets[k]!
            mlp += floats[o..<o + shapes[k]!.reduce(1, *)]
        }
        buffer = device.makeBuffer(bytes: mlp, length: mlp.count * 4)!
        mlpOffsets = (at[0], at[1], at[2], at[3], at[4], at[5])
    }

    static let mlpNames = ["mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias", "mlp.4.weight", "mlp.4.bias"]
    /// Where each MLP tensor starts in buffer.
    let mlpOffsets: (Int32, Int32, Int32, Int32, Int32, Int32)

    /// The side of each of the 16 feature textures, in the order the shaders read them. The joint network has
    /// 4 textures per level. The per-channel model has 2 per level for the shared density levels 0 and 1, then
    /// 2 per channel for levels 2 and 3: red, green, blue.
    func featureSizes(_ n: Int) -> [Int] {
        arch == "joint" ? (0..<16).map { n >> ($0 / 4) } : [n, n, n / 2, n / 2] + Array(repeating: n / 4, count: 6) + Array(repeating: n / 8, count: 6)
    }
}

final class Renderer: NSObject, MTKViewDelegate {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let pipeline: MTLRenderPipelineState
    let floatPipeline: MTLRenderPipelineState  // the same shader into float targets, for the dump modes
    var scene: Scene
    var weights: Weights?
    /// 16 RGBA textures of features, laid out as Weights.featureSizes says. Empty until features are loaded or computed.
    var features: [MTLTexture] = []
    var scale: Float = 1
    var encoder: Encoder?
    var encoderMs: Double = 0  // the last scene change, from request to finished GPU work
    var selected: Int?
    /// Multiplies the fixed exposure of 0.15 of the largest emission. The - and = keys change it.
    var exposure: Float = 1
    var camera: Camera
    var albedo: MTLTexture!
    /// The sun's light that each room voxel reflects, from sunBounce, as the front set has it.
    var sunEmission: MTLTexture?
    /// Sunlight through the windows, for a far-field model on the fine grid. sunAngles is the direction toward
    /// the sun: azimuth from +x toward +z, and elevation, in degrees. sunPower is its irradiance on a surface
    /// facing it, in multiples of pi times the room's brightest emission: 1 is a whole hemisphere of the
    /// brightest sky. --sun az,el,power sets them, and --no-sun and the s key turn it off. The default throws a
    /// patch through the window in the x = 15 wall onto the floor. bounceGain scales the sun's bounce emission,
    /// for checking the encoder's response.
    /// sunSize is the sun's angular size, the cone's full angle in degrees: its shadows' penumbra widens with the
    /// distance from what casts them. --sun-size sets it, and 0 gives a sharp sun.
    var sunAngles = SIMD2<Float>(160, 35), sunPower: Float = 3, sunOn = true, bounceGain: Float = 1, sunSize: Float = 4
    static let sunColor = SIMD3<Float>(1, 0.9, 0.75)
    /// The scale the model reads and writes light in, for a room whose brightest emission is scale. A model trained
    /// on sun rooms adds the sun's irradiance in its brightest channel while the sun shines, as train_decoder's
    /// room_scale does. The sun's own uniforms and the exposure stay on the emission's scale.
    func modelScale(_ scale: Float) -> Float {
        if weights?.target == "indirect" { return glowScale }
        let (sun, sunE) = sunUniforms(scale: scale)
        return weights?.sun == true && sun.w > 0 ? scale + max(sunE.x, sunE.y, sunE.z) : scale
    }
    /// The sun's direction, with w 1 when it shines, and its irradiance, for a room whose brightest emission is scale.
    func sunUniforms(scale: Float) -> (SIMD4<Float>, SIMD4<Float>) {
        let az = sunAngles.x * .pi / 180, el = sunAngles.y * .pi / 180
        let L = SIMD3<Float>(cos(el) * cos(az), sin(el), cos(el) * sin(az))
        let on = sunOn && weights?.traced == true && fineSource != nil
        return (SIMD4(L, on ? 1 : 0), SIMD4(Renderer.sunColor * sunPower * .pi * scale, cos(sunSize / 2 * .pi / 180)))
    }
    /// The sun's shadow map of the meshes, which shadows the sun that traceNear adds. It is drawn again only when
    /// a piece or the sun moves: sunMapKey is what it was last drawn with.
    var sunMap: MTLTexture?
    var sunMapKey: [Float] = []
    let sunMapPipeline: MTLRenderPipelineState
    /// The sphere that holds the room, which the shadow map covers: its center, and its radius in w.
    var sunSphere: SIMD4<Float> {
        let lo = SIMD3<Float>(scene.bounds.lo), hi = SIMD3<Float>(scene.bounds.hi)
        return SIMD4((lo + hi) / 2, simd_length(hi - lo) / 2)
    }
    var emission: MTLTexture!
    let encodeQueue: MTLCommandQueue  // its own queue, so scene changes run beside the frames instead of before them
    let stampPipeline: MTLComputePipelineState
    /// The loaded room's meshes, drawn in place of the voxels, and the pipelines that draw them.
    var mesh: RoomMesh?
    let meshPipeline: MTLRenderPipelineState
    let meshShadePipeline: MTLRenderPipelineState
    let meshFloatPipeline: MTLRenderPipelineState  // the shade pass into float targets, for the dump modes
    let depthState: MTLDepthStencilState
    let decodePipeline: MTLComputePipelineState
    let decodePerChannelPipeline: MTLComputePipelineState
    let tracePipeline: MTLComputePipelineState, denoisePipeline: MTLComputePipelineState
    /// The denoiser's ping-pong pairs: visibility and its variance, then the small lights' light and its variance.
    var denoiseTex: [MTLTexture] = []
    /// Edge-aware smoothing of the traced visibility, and in far mode of the small lights' light, as mesh_picture does.
    /// The d key and --no-denoise turn it off.
    var denoise = true
    /// Whether a far-field model's picture shows its direct light and its indirect light, for the l and i keys.
    var showDirect = true, showIndirect = true
    /// The denoiser's passes, at least 2, at steps of 1, 2, 4 and so on pixels. --denoise-passes sets it. 2 look the
    /// same as 4 once the history has filled, and save 2 ms at 1080p.
    var denoisePasses = 2
    /// A far-field model's traced parts, at the size of the last frame: the near-field rays' hits' emission and
    /// the share of rays that got out, then the small lights' light.
    var nearTex: MTLTexture?, directTex: MTLTexture?
    /// The small lights, for a far-field model: their faces (center, normal, radiance), and a mask of their voxels.
    var facesBuffer: MTLBuffer?, faceCount = 0
    /// Each light's record for directLights: its faces' center and first face, low corner and face count, high
    /// corner and luminance, 12 floats. An indirect model's lights sample by light, then by face.
    var lightsBuffer: MTLBuffer?, lightCount = 0
    /// The small lights' faces' center, and the radius that holds them in w, or -1 without small lights.
    var lightSphere = SIMD4<Float>(0, 0, 0, -1)
    var smallMask: MTLTexture?
    /// Near-field and shadow rays per pixel and frame for a far-field model. --rays and --direct-rays set them.
    /// With the history on, the frames add up to many more. --no-accumulate --rays 16 --direct-rays 4
    /// --denoise-passes 4 draws the frame as it was before the history.
    var rays = 4, directRays = 2
    /// The traced parts' running average over the last historyFrames frames, see traceNear. The t key and
    /// --no-accumulate turn it off. history holds two sets of (near-field parts, small lights' light, point):
    /// historyParity says which set is the last frame's, and historyValid whether it holds a frame to reuse.
    /// A moved piece drops it only where the piece may have changed the traced parts, see touchedByMove in the
    /// shaders: historyBoxes is where the pieces were, as place gives it.
    var accumulate = true
    let historyFrames: Int32 = 16
    var history: [MTLTexture] = []
    var historyParity = 0, historyValid = false
    var historyBoxes: [SIMD3<Float>] = []
    var prevCamera = (SIMD4<Float>(), SIMD4<Float>(), SIMD4<Float>(), SIMD4<Float>())
    var frameIndex: Int32 = 0
    /// Each piece's place off its box's whole voxels, from a drag, so a dragged piece follows the mouse smoothly.
    /// The mesh draws there exactly, and the fine grid is stamped at the nearest fine voxel. The room's own grid,
    /// which the encoder and the model read, keeps the box's whole voxels.
    var offsets: [Int: SIMD3<Float>] = [:]
    /// Piece i's move from where the room file put it, in voxels, with its offset.
    func place(_ i: Int) -> SIMD3<Float> { SIMD3<Float>(scene.boxes[i].lo &- scene.origins[i]) + (offsets[i] ?? .zero) }
    /// Frames --snapshot draws before it keeps one, so the history has filled.
    var snapshotFrames = 32
    /// The contact trial: a full model's irradiance times the cosine-weighted visibility of short rays from each
    /// mesh point, as mesh_picture traces them. The c key and --contact turn it on. It is a stand-in until a
    /// far-field model is trained: the model already learned the near field's light, so this darkens corners twice.
    var contact = false
    /// The fine grid that the near-field and shadow rays walk, from --fine: the file's grid of base, owners and
    /// emitting voxels, the grid stamped at the pieces' current places, and its mask of blocks that hold anything.
    /// The frame stamps it itself when a piece has moved, not the scene change, which runs behind the encoder and
    /// would leave the shadows a few frames behind the meshes. fineShift is what it was last stamped with.
    var fineSource: MTLTexture?, fineGrid: MTLTexture?, fineMask: MTLTexture?, fineCoarse: MTLTexture?
    var fineShift: [SIMD4<Int32>] = []
    let stampFinePipeline: MTLComputePipelineState, maskFinePipeline: MTLComputePipelineState
    let sunBouncePipeline: MTLComputePipelineState
    let glowInputPipeline: MTLComputePipelineState
    /// An indirect model's mean glow, train_decoder.room_scale's scale: its sum (float) and count (uint) from sunBounce.
    let glowStats: MTLBuffer
    var glowScale: Float = 1
    /// The fine grid and masks again, stamped by each scene change for sunBounce. The scene change runs on its
    /// own queue, so it can't read the frame's grid while a frame may be stamping it.
    var bounceFine: MTLTexture?, bounceMask: MTLTexture?, bounceCoarse: MTLTexture?
    var irradiance: MTLTexture?  // decodePixels' output, at the size of the last frame
    lazy var packedMLP: (weights: MTLBuffer, biases: MTLBuffer)? = weights.map(packMLP)
    var gbuffer: [MTLTexture] = []  // point, normal and albedo, then depth, at the size of the last frame
    var gpuMs: Double = 0
    var frameMs: Double = 0
    private var lastFrame: CFTimeInterval = 0
    /// Plain sums for the window title's averages, which the title reads and resets about twice a second. Both
    /// change only on the main thread: draw runs there, and the GPU time hops there from its completion handler.
    private var gpuSum: Double = 0, gpuCount = 0, frames = 0, since: CFTimeInterval = CACurrentMediaTime()

    /// The mean GPU frame time and the frames shown per second since the last call, then starts a new window.
    func takeFrameStats() -> (gpuMs: Double, fps: Double) {
        let now = CACurrentMediaTime()
        defer { gpuSum = 0; gpuCount = 0; frames = 0; since = now }
        return (gpuCount > 0 ? gpuSum / Double(gpuCount) : 0, Double(frames) / max(now - since, 1e-3))
    }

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
        stampPipeline = try device.makeComputePipelineState(function: lib.makeFunction(name: "stamp")!)
        desc.fragmentFunction = lib.makeFunction(name: "shadeMesh")
        meshFloatPipeline = try device.makeRenderPipelineState(descriptor: desc)
        desc.colorAttachments[0].pixelFormat = pixelFormat
        meshShadePipeline = try device.makeRenderPipelineState(descriptor: desc)
        let g = MTLRenderPipelineDescriptor()
        g.vertexFunction = lib.makeFunction(name: "meshVertex")
        g.fragmentFunction = lib.makeFunction(name: "meshGBuffer")
        for (i, f) in [MTLPixelFormat.rgba32Float, .rgba16Float, .rgba16Float].enumerated() { g.colorAttachments[i].pixelFormat = f }
        g.depthAttachmentPixelFormat = .depth32Float
        meshPipeline = try device.makeRenderPipelineState(descriptor: g)
        let sm = MTLRenderPipelineDescriptor()
        sm.vertexFunction = lib.makeFunction(name: "sunMapVertex")
        sm.fragmentFunction = lib.makeFunction(name: "sunMapFragment")
        sm.depthAttachmentPixelFormat = .depth32Float
        sunMapPipeline = try device.makeRenderPipelineState(descriptor: sm)
        let ds = MTLDepthStencilDescriptor()
        ds.depthCompareFunction = .less
        ds.isDepthWriteEnabled = true
        depthState = device.makeDepthStencilState(descriptor: ds)!
        decodePipeline = try device.makeComputePipelineState(function: lib.makeFunction(name: "decodePixels")!)
        decodePerChannelPipeline = try device.makeComputePipelineState(function: lib.makeFunction(name: "decodePixelsPerChannel")!)
        tracePipeline = try device.makeComputePipelineState(function: lib.makeFunction(name: "traceNear")!)
        denoisePipeline = try device.makeComputePipelineState(function: lib.makeFunction(name: "denoiseNear")!)
        stampFinePipeline = try device.makeComputePipelineState(function: lib.makeFunction(name: "stampFine")!)
        maskFinePipeline = try device.makeComputePipelineState(function: lib.makeFunction(name: "maskFine")!)
        sunBouncePipeline = try device.makeComputePipelineState(function: lib.makeFunction(name: "sunBounce")!)
        glowInputPipeline = try device.makeComputePipelineState(function: lib.makeFunction(name: "glowInput")!)
        glowStats = device.makeBuffer(length: 8, options: .storageModeShared)!
        if let p = scene.meshPrefix { mesh = try RoomMesh(device: device, prefix: p) }
        encodeQueue = device.makeCommandQueue()!
        self.scene = scene
        let n = Float(scene.n)
        camera = Camera(target: [n / 2, n / 3, n / 2], distance: 2.0 * n)
        if scene.hasBase {
            // The living room is lit by a small bulb and the window, far dimmer on average than its brightest
            // emitter, which the exposure follows. The decoder also renders it about a third too dark.
            exposure = 5
            // A loaded room may fill only part of the grid, so the camera frames the room itself.
            let lo = SIMD3<Float>(scene.bounds.lo), hi = SIMD3<Float>(scene.bounds.hi)
            camera = Camera(target: (lo + hi) / 2, distance: 1.2 * simd_reduce_max(hi - lo))
        }
        super.init()
        upload()
    }

    /// Rebuilds the room's grids and feature volume from its boxes, all on the GPU, into the back set of textures,
    /// then swaps it to the front. With wait set it finishes before returning. Otherwise the frames keep drawing
    /// the old front set until the new one is done. A change that arrives meanwhile is picked up once this one
    /// finishes, from the scene as it is then, so stale drag positions are skipped.
    func upload(wait: Bool = true) {
        let n = scene.n
        if back == nil || back!.albedo.width != n { (back, albedo, emission) = (makeSet(n), nil, nil) }
        // The back set's feature textures were made before the weights loaded, at the joint network's sizes.
        if back!.features.map(\.width) != featureSizes(n) { back!.features = makeFeatures(n) }
        let set = back!
        if weights?.traced == true { findSmallLights(every: weights!.target == "indirect") }
        let indirect = weights?.target == "indirect"
        let useEncoder = weights != nil && !featuresFromFile
        if useEncoder && encoder?.n != n { encoder = try! Encoder(device: device, weights: weights!, n: n) }
        if roomBuffers == nil { makeRoomBuffers() }
        let room = roomBuffers!
        // The largest emission, from the boxes and the base grid. Sprites carry no light in the rooms made so far.
        let newScale = max(scene.boxes.map { $0.emission.max() }.max() ?? 0, room.baseScale)
        let start = CACurrentMediaTime()
        let cb = MPSCommandBuffer(from: encodeQueue)
        var args = StampArgs(n: UInt32(n), count: UInt32(scene.boxes.count), writeInput: useEncoder ? (indirect ? 2 : 1) : 0,
                             hasBase: scene.hasBase ? 1 : 0, scale: modelScale(newScale))
        var boxes = scene.boxes.map { b in
            GpuBox(lo: SIMD4(SIMD3<Float>(b.lo), 0), hi: SIMD4(SIMD3<Float>(b.hi), 0), albedo: SIMD4(b.albedo, 1),
                   emission: SIMD4(b.emission, 0), sprite: SIMD4(b.sprite, 0, 0, 0))
        }
        if boxes.isEmpty { boxes = [GpuBox()] }
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(stampPipeline)
        enc.setBytes(&args, length: MemoryLayout<StampArgs>.stride, index: 0)
        enc.setBytes(&boxes, length: MemoryLayout<GpuBox>.stride * boxes.count, index: 1)
        enc.setBuffer(encoder?.inputBuffer ?? device.makeBuffer(length: 16), offset: 0, index: 2)
        enc.setBuffers([room.emission, room.albedo, room.sprites], offsets: [0, 0, 0], range: 3..<6)
        enc.setTextures([set.albedo, set.emission], range: 0..<2)
        enc.dispatchThreads(MTLSize(width: n, height: n, depth: n), threadsPerThreadgroup: MTLSize(width: 4, height: 4, depth: 4))
        if let src = fineSource, let fine = bounceFine, let mask = bounceMask, let coarse = bounceCoarse, let small = smallMask {
            // The sun's bounce, from the pieces' current places on the fine grid, into the encoder's input. It
            // runs on every scene change, so it follows a moved piece, and writes zeros when the sun is off.
            encodeFineStamp(enc, shift: fineShifts(), fine: fine, mask: mask, coarse: coarse)
            let (sun, sunE) = sunUniforms(scale: newScale)
            var b = BounceArgs(sun: sun, sunE: sunE, scale: modelScale(newScale), gain: bounceGain, k: Int32(src.width / n),
                               writeInput: useEncoder ? 1 : 0, faces: indirect ? Int32(faceCount) : 0, lightRays: 16,
                               indirect: indirect ? 1 : 0, lights: Int32(lightCount))
            // The mean glow's sum and count start at zero. Only one upload runs at a time, so one buffer serves.
            memset(glowStats.contents(), 0, 8)
            enc.setComputePipelineState(sunBouncePipeline)
            enc.setBytes(&b, length: MemoryLayout<BounceArgs>.stride, index: 0)
            enc.setBuffer(encoder?.inputBuffer ?? device.makeBuffer(length: 16), offset: 0, index: 1)
            enc.setBuffer(facesBuffer ?? device.makeBuffer(length: 36), offset: 0, index: 2)
            enc.setBuffer(glowStats, offset: 0, index: 3)
            enc.setBuffer(glowStats, offset: 4, index: 4)
            enc.setBuffer(lightsBuffer ?? device.makeBuffer(length: 48), offset: 0, index: 5)
            enc.setTextures([set.albedo, set.emission, small, fine, mask, coarse, src, set.sun], range: 0..<8)
            enc.dispatchThreads(MTLSize(width: n, height: n, depth: n), threadsPerThreadgroup: MTLSize(width: 4, height: 4, depth: 4))
            if indirect && useEncoder {
                enc.setComputePipelineState(glowInputPipeline)
                enc.setBuffer(encoder!.inputBuffer, offset: 0, index: 0)
                enc.setBuffer(glowStats, offset: 0, index: 1)
                enc.setBuffer(glowStats, offset: 4, index: 2)
                enc.setTexture(set.sun, index: 0)
                enc.dispatchThreads(MTLSize(width: n, height: n, depth: n), threadsPerThreadgroup: MTLSize(width: 4, height: 4, depth: 4))
            }
        }
        enc.endEncoding()
        if useEncoder { encoder!.encode(to: cb, into: set.features) }
        // MPSGraph spreads its work over command buffers of its own, so their GPU timestamps miss most of it.
        // The time from the request to the finished work is what a drag feels, so that is what gets reported.
        let finish = { [unowned self] in
            // The finished set goes to the front, and the old front becomes the next back set.
            let old = (albedo, emission, features, sunEmission)
            (albedo, emission, scale, sunEmission) = (set.albedo, set.emission, newScale, set.sun)
            if indirect {
                // The mean glow this upload measured, which its features were normalized by.
                let p = glowStats.contents()
                let count = p.load(fromByteOffset: 4, as: UInt32.self)
                glowScale = count > 0 ? p.load(as: Float.self) / Float(count) : 1
            }
            if useEncoder { features = set.features }
            if let a = old.0, let e = old.1 {
                back = Volume(albedo: a, emission: e, features: useEncoder && old.2.count == 16 ? old.2 : makeFeatures(n),
                              sun: old.3 ?? zeroGrid(n))
            } else {
                back = makeSet(n)  // the first build: there was no front set to reuse
            }
            encoderMs = (CACurrentMediaTime() - start) * 1e3
            busy = false
        }
        busy = true
        dirty = false
        if wait {
            cb.commit()
            cb.waitUntilCompleted()
            finish()
            return
        }
        cb.addCompletedHandler { _ in
            DispatchQueue.main.async {
                finish()
                if self.dirty { self.upload(wait: false) }
            }
        }
        cb.commit()
    }

    /// Each piece's shift on the fine grid, in fine voxels, to the nearest fine voxel, with w 1 for a piece that moved.
    func fineShifts() -> [SIMD4<Int32>] {
        let k = Float(fineSource!.width / scene.n)
        return scene.boxes.indices.map { i in
            let s = SIMD3<Int32>((place(i) * k).rounded(.toNearestOrAwayFromZero))
            return SIMD4(s, s == .zero ? 0 : 1)
        }
    }

    /// The fine grid with each piece moved by shift, from fineSource, then its two masks.
    func encodeFineStamp(_ enc: MTLComputeCommandEncoder, shift: [SIMD4<Int32>], fine: MTLTexture, mask: MTLTexture, coarse: MTLTexture) {
        var shift = shift
        enc.setComputePipelineState(stampFinePipeline)
        enc.setBytes(&shift, length: MemoryLayout<SIMD4<Int32>>.stride * max(shift.count, 1), index: 0)
        var moved = shift.indices.filter { shift[$0].w == 1 }.map(Int32.init)
        var count = Int32(moved.count)
        enc.setBytes(&count, length: 4, index: 1)
        enc.setBytes(&moved, length: 4 * max(moved.count, 1), index: 2)
        enc.setTextures([fineSource!, fine], range: 0..<2)
        enc.dispatchThreads(MTLSize(width: fine.width, height: fine.width, depth: fine.width),
                            threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))
        enc.setComputePipelineState(maskFinePipeline)
        var b = Int32(fine.width / mask.width)
        enc.setBytes(&b, length: 4, index: 0)
        enc.setTextures([fine, mask], range: 0..<2)
        enc.dispatchThreads(MTLSize(width: mask.width, height: mask.width, depth: mask.width),
                            threadsPerThreadgroup: MTLSize(width: 4, height: 4, depth: 4))
        b = Int32(mask.width / coarse.width)
        enc.setBytes(&b, length: 4, index: 0)
        enc.setTextures([mask, coarse], range: 0..<2)
        enc.dispatchThreads(MTLSize(width: coarse.width, height: coarse.width, depth: coarse.width),
                            threadsPerThreadgroup: MTLSize(width: 4, height: 4, depth: 4))
    }

    /// For a drag: rebuild as soon as the GPU is free, from the latest scene.
    /// Puts box i's low corner at `at`, in voxels, kept inside the room's bounds, without snapping. The box takes
    /// the nearest whole voxels, for the room's grid, and the rest goes in offsets.
    func move(_ i: Int, to at: SIMD3<Float>) {
        var b = scene.boxes[i], at = at
        let size = SIMD3<Float>(b.hi &- b.lo)
        at.x = min(max(at.x, Float(scene.bounds.lo.x)), Float(scene.bounds.hi.x) - size.x)
        at.z = min(max(at.z, Float(scene.bounds.lo.z)), Float(scene.bounds.hi.z) - size.z)
        let lo = SIMD3<Int32>(at.rounded(.toNearestOrAwayFromZero))
        offsets[i] = at - SIMD3<Float>(lo)
        if lo != b.lo {
            b.lo = lo
            b.hi = lo &+ SIMD3<Int32>(size)
            scene.boxes[i] = b
            sceneChanged()
        }
    }

    func sceneChanged() {
        dirty = true
        if !busy { upload(wait: false) }
    }

    struct Volume { var albedo: MTLTexture; var emission: MTLTexture; var features: [MTLTexture]; var sun: MTLTexture }
    var back: Volume?
    var busy = false, dirty = false

    /// The scene's base grid and sprites on the GPU, uploaded once, since a drag only moves boxes.
    /// The starter room has neither, and gets small placeholders.
    struct RoomBuffers { var emission: MTLBuffer; var albedo: MTLBuffer; var sprites: MTLBuffer; var baseScale: Float }
    var roomBuffers: RoomBuffers?

    func makeRoomBuffers() {
        func buffer(_ a: [SIMD4<Float>]) -> MTLBuffer {
            a.isEmpty ? device.makeBuffer(length: 16)! : device.makeBuffer(bytes: a, length: a.count * 16)!
        }
        let baseScale = scene.baseEmission.map { simd_reduce_max(SIMD3($0.x, $0.y, $0.z)) }.max() ?? 0
        roomBuffers = RoomBuffers(emission: buffer(scene.baseEmission), albedo: buffer(scene.baseAlbedo),
                                  sprites: buffer(scene.sprites), baseScale: baseScale)
    }

    /// A 3D rgba32Float texture's contents, x fastest, by a blit into a shared buffer, whatever its storage mode.
    func readGrid(_ t: MTLTexture) -> [Float] {
        let n = t.width, bytes = 16 * n * n * n
        let buf = device.makeBuffer(length: bytes, options: .storageModeShared)!
        let cb = encodeQueue.makeCommandBuffer()!, blit = cb.makeBlitCommandEncoder()!
        blit.copy(from: t, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: n, height: n, depth: n), to: buf, destinationOffset: 0,
                  destinationBytesPerRow: 16 * n, destinationBytesPerImage: 16 * n * n)
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return Array(UnsafeBufferPointer(start: buf.contents().bindMemory(to: Float.self, capacity: 4 * n * n * n), count: 4 * n * n * n))
    }

    func makeSet(_ n: Int) -> Volume {
        func grid() -> MTLTexture {
            let d = MTLTextureDescriptor()
            d.textureType = .type3D
            d.pixelFormat = .rgba32Float
            d.width = n; d.height = n; d.depth = n
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            return device.makeTexture(descriptor: d)!
        }
        return Volume(albedo: grid(), emission: grid(), features: makeFeatures(n), sun: zeroGrid(n))
    }

    /// A 3D grid of zeros, for the sun's emission until sunBounce writes it, or when there is no sun.
    func zeroGrid(_ n: Int) -> MTLTexture {
        let d = MTLTextureDescriptor()
        d.textureType = .type3D
        d.pixelFormat = .rgba32Float
        d.width = n; d.height = n; d.depth = n
        d.usage = [.shaderRead, .shaderWrite]
        let t = device.makeTexture(descriptor: d)!
        let zeros = [Float](repeating: 0, count: 4 * n * n * n)
        t.replace(region: MTLRegionMake3D(0, 0, 0, n, n, n), mipmapLevel: 0, slice: 0, withBytes: zeros,
                  bytesPerRow: 16 * n, bytesPerImage: 16 * n * n)
        return t
    }

    /// reference.small_lights on the CPU, for a far-field model, whose lighting samples them directly:
    /// groups of touching emissive voxels, 26-connected, whose bounding box's longest side is at most 3n/32 voxels.
    /// Their faces that border an empty voxel go to facesBuffer, and their voxels to smallMask.
    /// With the fine grid, every face that borders a voxel outside the light goes in. A lamp's shade can fill
    /// the room voxels around its bulb, which would leave only the faces facing out of the shade's opening, and
    /// the inside of the shade dark. On the fine grid there is air between the two, and the fine shadow rays
    /// decide what each face lights.
    func findSmallLights(every: Bool = false) {
        let n = scene.n, (emission, albedo) = scene.voxelize()
        let lit = emission.map { $0.x + $0.y + $0.z > 0 }
        var group = [Int](repeating: -1, count: n * n * n)
        var faces: [Float] = [], lights: [Float] = [], mask = [UInt8](repeating: 0, count: n * n * n)
        let index = { (v: SIMD3<Int>) in (v.z * n + v.y) * n + v.x }
        for start in 0..<lit.count where lit[start] && group[start] < 0 {
            // Flood the group from start, keeping its voxels and its bounding box.
            var stack = [start], members: [SIMD3<Int>] = []
            group[start] = start
            var lo = SIMD3(repeating: n), hi = SIMD3(repeating: -1)
            while let i = stack.popLast() {
                let v = SIMD3(i % n, (i / n) % n, i / (n * n))
                members.append(v)
                lo = pointwiseMin(lo, v); hi = pointwiseMax(hi, v)
                for dz in -1...1 { for dy in -1...1 { for dx in -1...1 {
                    let w = v &+ SIMD3(dx, dy, dz)
                    guard all(w .>= 0), all(w .< n) else { continue }
                    let j = index(w)
                    if lit[j] && group[j] < 0 { group[j] = start; stack.append(j) }
                } } }
            }
            // An indirect model samples every light directly. A light bigger than a small one is marked 64, not
            // 255, so the sun still passes through a window's panel (sunVisible), as reference.sky_of has it.
            let small = (hi &- lo &+ 1).max() <= 3 * n / 32
            guard small || every else { continue }
            let first = faces.count / 9
            for v in members {
                let e = emission[index(v)]
                mask[index(v)] = small ? 255 : 64
                for axis in 0..<3 { for sign in [1, -1] {
                    var d = SIMD3<Int>.zero
                    d[axis] = sign
                    let w = v &+ d
                    // A big light keeps reference.small_lights' rule, faces that border an empty voxel: a window's
                    // faces into its emitting frame would count the panel twice.
                    guard all(w .>= 0), all(w .< n), fineSource == nil || !small ? albedo[index(w)].w == 0 : group[index(w)] != start else { continue }
                    let c = SIMD3<Float>(v) + 0.5 + 0.5 * SIMD3<Float>(d)
                    faces += [c.x, c.y, c.z, Float(d.x), Float(d.y), Float(d.z), e.x, e.y, e.z]
                } }
            }
            // The light's record, from the faces it just added.
            let count = faces.count / 9 - first
            if count > 0 {
                var c = SIMD3<Float>.zero, lo = SIMD3<Float>(repeating: .infinity), hi = -lo, lum: Float = 0
                for f in first..<first + count {
                    let p = SIMD3(faces[9 * f], faces[9 * f + 1], faces[9 * f + 2])
                    c += p / Float(count); lo = simd_min(lo, p - 0.5); hi = simd_max(hi, p + 0.5)
                    lum += (faces[9 * f + 6] + faces[9 * f + 7] + faces[9 * f + 8]) / 3 / Float(count)
                }
                lights += [c.x, c.y, c.z, Float(first), lo.x, lo.y, lo.z, Float(count), hi.x, hi.y, hi.z, lum]
            }
        }
        faceCount = faces.count / 9
        lightCount = lights.count / 12
        lightsBuffer = lights.isEmpty ? device.makeBuffer(length: 48) : device.makeBuffer(bytes: lights, length: lights.count * 4)
        let centers = (0..<faceCount).map { SIMD3<Float>(faces[9 * $0], faces[9 * $0 + 1], faces[9 * $0 + 2]) }
        if let first = centers.first {
            let lo = centers.reduce(first, simd_min), hi = centers.reduce(first, simd_max)
            lightSphere = SIMD4((lo + hi) / 2, simd_length(hi - lo) / 2 + 0.5)
        }
        facesBuffer = faces.isEmpty ? device.makeBuffer(length: 36) : device.makeBuffer(bytes: faces, length: faces.count * 4)
        let d = MTLTextureDescriptor()
        d.textureType = .type3D
        d.pixelFormat = .r8Unorm
        d.width = n; d.height = n; d.depth = n
        d.usage = [.shaderRead]
        smallMask = device.makeTexture(descriptor: d)!
        smallMask!.replace(region: MTLRegionMake3D(0, 0, 0, n, n, n), mipmapLevel: 0, slice: 0, withBytes: mask,
                           bytesPerRow: n, bytesPerImage: n * n)
    }

    /// The fine grid from living_room.py --fine: one byte per fine voxel, x fastest. Call before upload.
    func loadFine(path: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        let nf = Int(round(pow(Double(data.count), 1.0 / 3)))
        precondition(nf * nf * nf == data.count && nf % scene.n == 0, "the fine grid must be a cube, a multiple of the room's size")
        func grid(_ m: Int) -> MTLTexture {
            let d = MTLTextureDescriptor()
            d.textureType = .type3D
            d.pixelFormat = .r8Uint
            d.width = m; d.height = m; d.depth = m
            d.usage = [.shaderRead, .shaderWrite]
            return device.makeTexture(descriptor: d)!
        }
        let t = grid(nf)
        data.withUnsafeBytes {
            t.replace(region: MTLRegionMake3D(0, 0, 0, nf, nf, nf), mipmapLevel: 0, slice: 0, withBytes: $0.baseAddress!,
                      bytesPerRow: nf, bytesPerImage: nf * nf)
        }
        // The stamped grid packs 2 x 2 x 2 fine voxels per byte. The mask's blocks are 4 fine voxels each way: at
        // 512^3 that measured faster than 8, one voxel of the room, or 2. The coarse mask's blocks are 16 fine voxels.
        precondition(nf % 16 == 0)
        (fineSource, fineGrid, fineMask, fineCoarse) = (t, grid(nf / 2), grid(nf / 4), grid(nf / 16))
        (bounceFine, bounceMask, bounceCoarse) = (grid(nf / 2), grid(nf / 4), grid(nf / 16))
    }

    func featureSizes(_ n: Int) -> [Int] { weights?.featureSizes(n) ?? (0..<16).map { n >> ($0 / 4) } }

    func makeFeatures(_ n: Int) -> [MTLTexture] {
        featureSizes(n).map { size in
            let d = MTLTextureDescriptor()
            d.textureType = .type3D
            d.pixelFormat = .rgba16Float
            d.width = size; d.height = size; d.depth = size
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            return device.makeTexture(descriptor: d)!
        }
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
        var u = Uniforms(camera, n: scene.n, aspect: Float(size.width / size.height), scale: modelScale(scale))
        u.mode = mode
        // The stamp marks each voxel with its box, so the tint follows the drawn set even mid-drag.
        if let i = selected { u.sel.x = Float(i + 1) }
        // The shaders expose by u.scale. Undo the sun's share in it, so the picture's level stays on the emission.
        u.sel.y = exposure * u.scale / scale
        u.sel.z = showDirect ? 1 : 0
        u.sel.w = showIndirect ? 1 : 0
        let lit = weights != nil && features.count == 16
        u.lit = lit ? 1 : 0
        if let w = weights {
            u.mlp = w.mlpOffsets
            u.perChannel = w.arch == "perchannel" ? 1 : 0
            u.far = w.target == "far" ? 1 : (w.target == "indirect" ? 2 : 0)
            // An indirect model's hits trace the glow from every light, which stands in for B.
            u.sunHits = w.sun && w.target == "far" ? 0 : 1
            u.inputs = Int32(w.inputs)
        }
        u.rays = Int32(rays); u.directRays = Int32(directRays); u.faces = Int32(faceCount); u.lights = Int32(lightCount)
        u.contact = contact ? 1 : 0
        if let f = fineSource { u.fine = Int32(f.width / scene.n) }
        if let mesh {
            encodeMesh(mesh, cb, pass: pass, size: size, u: &u, lit: lit)
            return
        }
        let enc = cb.makeRenderCommandEncoder(descriptor: pass)!
        enc.setRenderPipelineState(mode == 0 && pass.colorAttachments[0].texture?.pixelFormat != .rgba32Float ? pipeline : floatPipeline)
        enc.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
        enc.setFragmentBuffer(weights?.buffer ?? device.makeBuffer(length: 16), offset: 0, index: 1)
        enc.setFragmentBuffer(facesBuffer ?? device.makeBuffer(length: 36), offset: 0, index: 2)
        if lit { enc.setFragmentTextures(features, range: 2..<18) }
        enc.setFragmentTexture(smallMask ?? albedo, index: 18)
        enc.setFragmentTexture(albedo, index: 0)
        enc.setFragmentTexture(emission, index: 1)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
    }

    /// The meshes into the G-buffer, then one fullscreen pass that lights each pixel with the decoder.
    func encodeMesh(_ mesh: RoomMesh, _ cb: MTLCommandBuffer, pass: MTLRenderPassDescriptor, size: CGSize, u: inout Uniforms, lit: Bool) {
        let w = Int(size.width), h = Int(size.height)
        if gbuffer.first?.width != w || gbuffer.first?.height != h {
            gbuffer = [MTLPixelFormat.rgba32Float, .rgba16Float, .rgba16Float, .depth32Float].map { f in
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: f, width: w, height: h, mipmapped: false)
                d.usage = [.renderTarget, .shaderRead]
                d.storageMode = .private
                return device.makeTexture(descriptor: d)!
            }
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: w, height: h, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            irradiance = device.makeTexture(descriptor: d)!
            nearTex = device.makeTexture(descriptor: d)!
            directTex = device.makeTexture(descriptor: d)!
            let pair = [device.makeTexture(descriptor: d)!, device.makeTexture(descriptor: d)!]
            history = (0..<6).map { _ in device.makeTexture(descriptor: d)! }
            historyValid = false
            d.pixelFormat = .rg32Float
            denoiseTex = [device.makeTexture(descriptor: d)!, device.makeTexture(descriptor: d)!] + pair
        }
        let gp = MTLRenderPassDescriptor()
        for i in 0..<3 {
            gp.colorAttachments[i].texture = gbuffer[i]
            gp.colorAttachments[i].loadAction = .clear
            gp.colorAttachments[i].clearColor = MTLClearColor()
            gp.colorAttachments[i].storeAction = .store
        }
        gp.depthAttachment.texture = gbuffer[3]
        gp.depthAttachment.clearDepth = 1
        gp.depthAttachment.storeAction = .dontCare
        let enc = cb.makeRenderCommandEncoder(descriptor: gp)!
        enc.setRenderPipelineState(meshPipeline)
        enc.setDepthStencilState(depthState)
        enc.setVertexBuffer(mesh.vertices, offset: 0, index: 0)
        enc.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
        enc.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
        let eye = camera.eye
        for d in mesh.draws {
            if let wall = d.wall, (eye[wall.axis] - wall.plane) * wall.sign < 0 { continue }
            var a = DrawArgs(color: SIMD4(d.color, 1), textured: d.texture == nil ? 0 : 1, cutout: d.cutout ? 1 : 0, piece: d.piece)
            if let e = d.emit { a.emit = SIMD4(e, 1) }
            if d.piece > 0 {
                let i = Int(d.piece) - 1
                a.offset = SIMD4(place(i), 0)
            }
            enc.setVertexBytes(&a, length: MemoryLayout<DrawArgs>.stride, index: 2)
            enc.setFragmentBytes(&a, length: MemoryLayout<DrawArgs>.stride, index: 2)
            enc.setFragmentTexture(d.texture ?? mesh.blank, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: d.first, vertexCount: d.count)
        }
        enc.endEncoding()
        if lit && (u.far != 0 || u.contact == 1), fineSource != nil, let fine = fineGrid, let mask = fineMask, let coarse = fineCoarse {
            // The fine grid with each piece moved by as much as its box, then its mask, in the frame's own
            // command buffer, so the near-field and shadow rays move with the meshes. About 1 ms, on frames where a piece moved,
            // which during a drag is most frames: a piece moves by the nearest fine voxel, an eighth of a voxel.
            let shift = fineShifts()
            if shift != fineShift {
                fineShift = shift
                let enc = cb.makeComputeCommandEncoder()!
                encodeFineStamp(enc, shift: shift, fine: fine, mask: mask, coarse: coarse)
                enc.endEncoding()
            }
        }
        if lit && (u.far != 0 || u.contact == 1) {
            // A far-field model's traced parts first, or the contact rays, one thread per pixel.
            // Only the shaded frames build on the history. A dump mode traces one fixed frame on top of the history
            // the shaded frames left, if any, and leaves the history as it was. So demo/export.py check gets the
            // same rays in each of its dumps, and after --frames frames those dumps are as settled as --snapshot.
            let places = scene.boxes.indices.map(place)
            let shaded = accumulate && u.mode == 0
            if !accumulate || places.count != historyBoxes.count { historyValid = false }
            // The space the moved pieces' boxes went through since the last frame: their old and new places.
            var lo = SIMD3<Float>(repeating: .infinity), hi = -lo
            if historyValid {
                for i in places.indices where places[i] != historyBoxes[i] {
                    let o = SIMD3<Float>(scene.origins[i]), size = SIMD3<Float>(scene.boxes[i].hi &- scene.boxes[i].lo)
                    for p in [historyBoxes[i], places[i]] { lo = simd_min(lo, o + p); hi = simd_max(hi, o + p + size) }
                }
            }
            u.moveLo = lo.x <= hi.x ? SIMD4(lo, 1) : .zero
            u.moveHi = lo.x <= hi.x ? SIMD4(hi, 0) : .zero
            u.light = lightSphere
            (u.sun, u.sunE) = sunUniforms(scale: scale)
            u.shadow = sunSphere
            // scene.bounds holds the walls too, one voxel each way. A little slack keeps the inner faces in.
            u.roomLo = SIMD4(SIMD3<Float>(scene.bounds.lo &+ 1) - 0.05, 0)
            u.roomHi = SIMD4(SIMD3<Float>(scene.bounds.hi &- 1) + 0.05, 0)
            if u.sun.w > 0 { encodeSunMap(mesh, cb, sun: u.sun, places: places) }
            historyBoxes = places
            u.history = historyValid ? historyFrames : 0
            (u.prevEye, u.prevForward, u.prevRight, u.prevUp) = prevCamera
            if shaded { frameIndex &+= 1; u.seed = frameIndex }
            let last = 3 * historyParity, next = 3 * (1 - historyParity)
            let t = cb.makeComputeCommandEncoder()!
            t.setComputePipelineState(tracePipeline)
            t.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
            t.setBuffer(facesBuffer ?? device.makeBuffer(length: 36), offset: 0, index: 1)
            t.setBuffer(lightsBuffer ?? device.makeBuffer(length: 48), offset: 0, index: 2)
            t.setTextures([gbuffer[0], gbuffer[1], albedo, emission, smallMask ?? albedo, nearTex, directTex, fineGrid ?? albedo, fineMask ?? albedo, fineSource ?? albedo, fineCoarse ?? albedo], range: 0..<11)
            t.setTextures(Array(history[last..<last + 3] + history[next..<next + 3]), range: 11..<17)
            t.setTexture(sunEmission ?? zeroGrid(1), index: 17)
            t.setTexture(sunMapTexture(), index: 18)
            t.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            if denoise {
                t.setComputePipelineState(denoisePipeline)
                t.setTextures([gbuffer[0], gbuffer[1], nearTex], range: 0..<3)
                t.setTexture(directTex, index: 5)
                t.setTexture(history[next + 2], index: 8)
                for i in 0..<denoisePasses {
                    var pass = SIMD2<Int32>(1 << i, i == denoisePasses - 1 ? 1 : 0)
                    t.setBytes(&pass, length: 8, index: 1)
                    t.setTexture(denoiseTex[(i + 1) % 2], index: 3)
                    t.setTexture(denoiseTex[i % 2], index: 4)
                    t.setTexture(denoiseTex[2 + (i + 1) % 2], index: 6)
                    t.setTexture(denoiseTex[2 + i % 2], index: 7)
                    t.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
                }
            }
            t.endEncoding()
            if shaded {
                historyParity = 1 - historyParity
                historyValid = true
                prevCamera = (SIMD4(u.eye, 0), SIMD4(u.forward, u.tanHalfFov), SIMD4(u.right, u.aspect), SIMD4(u.up, 0))
            }
        }
        if lit {
            // The decoder for every pixel, one SIMD group per 8 x 4 tile.
            let c = cb.makeComputeCommandEncoder()!
            c.setComputePipelineState(u.perChannel == 1 ? decodePerChannelPipeline : decodePipeline)
            c.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
            c.setBuffer(packedMLP!.weights, offset: 0, index: 1)
            c.setBuffer(packedMLP!.biases, offset: 0, index: 2)
            c.setTextures([gbuffer[0], gbuffer[1]], range: 0..<2)
            c.setTextures(features, range: 2..<18)
            c.setTexture(irradiance, index: 18)
            c.setTextures([nearTex, directTex, albedo, emission], range: 19..<23)
            c.dispatchThreadgroups(MTLSize(width: (w + 7) / 8, height: (h + 3) / 4, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            c.endEncoding()
        }
        let shade = cb.makeRenderCommandEncoder(descriptor: pass)!
        shade.setRenderPipelineState(pass.colorAttachments[0].texture?.pixelFormat == .rgba32Float ? meshFloatPipeline : meshShadePipeline)
        shade.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
        shade.setFragmentTexture(gbuffer[0], index: 0)
        shade.setFragmentTexture(gbuffer[1], index: 1)
        shade.setFragmentTexture(gbuffer[2], index: 18)
        shade.setFragmentTexture(irradiance, index: 19)
        shade.setFragmentTextures([nearTex, directTex], range: 20..<22)
        shade.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        shade.endEncoding()
    }

    /// The sun's shadow map, 2048 texels across the room's sphere: about 0.05 voxels a texel in the living room.
    func sunMapTexture() -> MTLTexture {
        if let m = sunMap { return m }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: 2048, height: 2048, mipmapped: false)
        d.usage = [.renderTarget, .shaderRead]
        d.storageMode = .private
        sunMap = device.makeTexture(descriptor: d)!
        return sunMap!
    }

    /// Draws every mesh but the emitting ones, like the sky behind the windows, into the sun's shadow map, with
    /// the walls the camera has cut away too, since they still block the sun. It is skipped when no piece and not the sun has moved since the last.
    func encodeSunMap(_ mesh: RoomMesh, _ cb: MTLCommandBuffer, sun: SIMD4<Float>, places: [SIMD3<Float>]) {
        var sh = [sun, sunSphere]
        let key = [sun.x, sun.y, sun.z] + places.flatMap { [$0.x, $0.y, $0.z] }
        if key == sunMapKey { return }
        sunMapKey = key
        let p = MTLRenderPassDescriptor()
        p.depthAttachment.texture = sunMapTexture()
        p.depthAttachment.loadAction = .clear
        p.depthAttachment.clearDepth = 1
        p.depthAttachment.storeAction = .store
        let enc = cb.makeRenderCommandEncoder(descriptor: p)!
        enc.setRenderPipelineState(sunMapPipeline)
        enc.setDepthStencilState(depthState)
        enc.setVertexBuffer(mesh.vertices, offset: 0, index: 0)
        enc.setVertexBytes(&sh, length: 32, index: 1)
        for d in mesh.draws where d.emit == nil {
            var a = DrawArgs(cutout: d.cutout ? 1 : 0, piece: d.piece)
            if d.piece > 0 { a.offset = SIMD4(place(Int(d.piece) - 1), 0) }
            enc.setVertexBytes(&a, length: MemoryLayout<DrawArgs>.stride, index: 2)
            enc.setFragmentBytes(&a, length: MemoryLayout<DrawArgs>.stride, index: 2)
            enc.setFragmentTexture(d.texture ?? mesh.blank, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: d.first, vertexCount: d.count)
        }
        enc.endEncoding()
    }

    /// The MLP laid out for decodePixels' matrix multiplies: each layer transposed to [in][out] and zero padded to
    /// multiples of 8, as half, and each bias repeated over 8 rows, as float. The joint network's 70 inputs pad to 72
    /// and its 3 outputs to 8. The per-channel model's 38 inputs pad to 40 and its 1 output to 8.
    func packMLP(_ w: Weights) -> (weights: MTLBuffer, biases: MTLBuffer) {
        var weights: [Float16] = [], biases: [Float] = []
        for layer in [0, 2, 4] {
            let W = w.offsets["mlp.\(layer).weight"]!, B = w.offsets["mlp.\(layer).bias"]!
            let shape = w.shapes["mlp.\(layer).weight"]!  // [out][in]
            let (inPad, outPad) = ((shape[1] + 7) / 8 * 8, (shape[0] + 7) / 8 * 8)
            var t = [Float](repeating: 0, count: inPad * outPad)
            for o in 0..<shape[0] { for i in 0..<shape[1] { t[i * outPad + o] = w.floats[W + o * shape[1] + i] } }
            var b = [Float](repeating: 0, count: 8 * outPad)
            for r in 0..<8 { for o in 0..<shape[0] { b[r * outPad + o] = w.floats[B + o] } }
            weights += t.map { Float16($0) }
            biases += b
        }
        return (device.makeBuffer(bytes: weights, length: weights.count * 2)!, device.makeBuffer(bytes: biases, length: biases.count * 4)!)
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
            let off = offsets[i] ?? .zero
            let t0 = (SIMD3<Float>(b.lo) + off - o) / d, t1 = (SIMD3<Float>(b.hi) + off - o) / d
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
        frames += 1
        let cb = queue.makeCommandBuffer()!
        encode(cb, pass: pass, size: view.drawableSize)
        cb.addCompletedHandler { [weak self] cb in
            let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1e3
            DispatchQueue.main.async {
                guard let self else { return }
                self.gpuMs = 0.9 * self.gpuMs + 0.1 * ms
                self.gpuSum += ms
                self.gpuCount += 1
            }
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
    func snapshot(width: Int, height: Int, frames: Int? = nil) -> [UInt8] {
        for _ in 1..<max(frames ?? snapshotFrames, 1) { _ = offscreen(.bgra8Unorm, width: width, height: height, mode: 0) }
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

/// Must match StampArgs in Shaders.swift.
struct StampArgs {
    var n: UInt32, count: UInt32, writeInput: UInt32, hasBase: UInt32, scale: Float
    var wall = SIMD4<Float>(Scene.wall, 1), floor = SIMD4<Float>(Scene.floor, 1), ceiling = SIMD4<Float>(Scene.ceiling, 1)
}

struct GpuBox {
    var lo = SIMD4<Float>(), hi = SIMD4<Float>(), albedo = SIMD4<Float>(), emission = SIMD4<Float>(), sprite = SIMD4<Int32>(-1, 0, 0, 0)
}

/// Must match BounceArgs in Shaders.swift.
struct BounceArgs {
    var sun: SIMD4<Float>, sunE: SIMD4<Float>, scale: Float, gain: Float, k: Int32, writeInput: Int32
    var faces: Int32, lightRays: Int32, indirect: Int32, lights: Int32
}
