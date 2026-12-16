import Metal
import MetalPerformanceShadersGraph

/// The conv net of train_decoder.Decoder.encode, or of PerChannel.encode, as an MPSGraph, built once per room size.
/// Its input is the 9-channel grid (emission / scale, sigma / SOLID, albedo) as [1, 9, x, y, z], which is
/// PyTorch's layout after encode's permute. PyTorch's weights are [out, in, kx, ky, kz], MPSGraph's OIDHW.
final class Encoder {
    let graph: MPSGraph
    let input: MPSGraphTensor
    let heads: [MPSGraphTensor]
    /// Each level's output as [batch][x][y][z][features]. The joint network gives one batch of 16 features per level.
    /// The per-channel model gives 8 features per level, one batch for the shared density levels and 3 for the others.
    let levels: [(batch: Int, feats: Int)]
    let n: Int
    let executable: MPSGraphExecutable
    /// The 9-channel input as [channel][x][y][z], and each level's features as levels says.
    let inputBuffer: MTLBuffer
    let outputs: [MTLBuffer]
    let pack: MTLComputePipelineState

    init(device: MTLDevice, weights w: Weights, n: Int) throws {
        self.n = n
        let graph = MPSGraph()
        self.graph = graph
        input = graph.placeholder(shape: [1, 9, n, n, n] as [NSNumber], dataType: .float32, name: nil)
        func conv(_ x: MPSGraphTensor, _ name: String, stride: Int = 1) -> MPSGraphTensor {
            let shape = w.shapes[name + ".weight"]!
            let k = shape[2]
            let pad = stride == 1 ? k / 2 : 0
            let d = MPSGraphConvolution3DOpDescriptor(
                strideInX: stride, strideInY: stride, strideInZ: stride,
                dilationRateInX: 1, dilationRateInY: 1, dilationRateInZ: 1, groups: 1,
                paddingLeft: pad, paddingRight: pad, paddingTop: pad, paddingBottom: pad, paddingFront: pad, paddingBack: pad,
                paddingStyle: .explicit, dataLayout: .NDHWC, weightsLayout: .DHWIO)!
            func constant(_ key: String, _ s: [Int]) -> MPSGraphTensor {
                let o = w.offsets[key]!, count = s.reduce(1, *)
                let data = w.floats[o..<o + count].withUnsafeBytes { Data($0) }
                return graph.constant(data, shape: s as [NSNumber], dataType: .float32)
            }
            // PyTorch's [out, in, kx, ky, kz] becomes [kx, ky, kz, in, out] for channels-last.
            let wt = graph.transpose(constant(name + ".weight", shape), permutation: [2, 3, 4, 1, 0], name: nil)
            let y = graph.convolution3D(x, weights: wt, descriptor: d, name: nil)
            return graph.addition(y, constant(name + ".bias", [1, 1, 1, 1, shape[0]]), name: nil)
        }
        let relu = { (x: MPSGraphTensor) in graph.reLU(with: x, name: nil) }
        // Level 0 runs as many of the shared residual blocks as the checkpoint's level0 says.
        let blocks0 = ["full": 2, "one": 1, "none": 0][w.level0]!
        func trunk(_ x: MPSGraphTensor, _ convs: String, _ blocks: Int) -> MPSGraphTensor {
            var h = x
            for b in 0..<blocks {
                h = graph.addition(h, conv(relu(conv(h, "\(convs).\(2 * b)")), "\(convs).\(2 * b + 1)"), name: nil)
            }
            return h
        }
        // The net runs channels-last, [1, x, y, z, channel], which suits the GPU's convolutions better.
        let x0 = graph.transpose(input, permutation: [0, 2, 3, 4, 1], name: nil)
        var out: [MPSGraphTensor] = []
        if w.arch == "joint" {
            var h = relu(conv(x0, "stem"))
            for level in 0..<4 {
                if level > 0 { h = relu(conv(h, "down", stride: 2)) }
                h = trunk(h, "convs", level == 0 ? blocks0 : 2)
                out.append(conv(h, "head"))
            }
            levels = Array(repeating: (1, 16), count: 4)
        } else {
            // PerChannel.encode. The density trunk runs once: the app's sigma is the same in every channel, because
            // the stamp writes it from the albedo's solid flag, so PyTorch's per-channel fallback for tinted
            // sigma never applies here. The channel trunk runs on the three channels as a batch of three.
            let first = w.channelStart
            var d = trunk(relu(conv(graph.sliceTensor(x0, dimension: 4, start: 3, length: 1, name: nil), "dstem")), "dconvs", blocks0)
            out.append(conv(d, "dheads.0"))
            // One color channel per batch entry, [3, x, y, z, 1], averaged to the first channel level's spacing.
            let f = 1 << first
            let ones = [Float](repeating: 1 / Float(f * f * f), count: f * f * f).withUnsafeBytes { Data($0) }
            let box = graph.constant(ones, shape: [f, f, f, 1, 1] as [NSNumber], dataType: .float32)
            let pool = MPSGraphConvolution3DOpDescriptor(
                strideInX: f, strideInY: f, strideInZ: f, dilationRateInX: 1, dilationRateInY: 1, dilationRateInZ: 1, groups: 1,
                paddingLeft: 0, paddingRight: 0, paddingTop: 0, paddingBottom: 0, paddingFront: 0, paddingBack: 0,
                paddingStyle: .explicit, dataLayout: .NDHWC, weightsLayout: .DHWIO)!
            func channels(_ start: Int) -> MPSGraphTensor {
                let c = graph.transpose(graph.sliceTensor(x0, dimension: 4, start: start, length: 3, name: nil),
                                        permutation: [4, 1, 2, 3, 0], name: nil)
                return graph.convolution3D(c, weights: box, descriptor: pool, name: nil)
            }
            let x = graph.concatTensors([channels(0), channels(6)], dimension: 4, name: nil)  // emission / scale, albedo
            var h: MPSGraphTensor?
            var shapes: [(Int, Int)] = [(1, 8)]
            for level in 1..<4 {
                d = trunk(relu(conv(d, "ddown", stride: 2)), "dconvs", 2)
                if level < first {
                    out.append(conv(d, "dheads.\(level)"))
                    shapes.append((1, 8))
                    continue
                }
                let s = n >> level
                let de = graph.broadcast(d, shape: [3, s, s, s, 16] as [NSNumber], name: nil)
                h = level == first ? relu(conv(graph.concatTensors([x, de], dimension: 4, name: nil), "stem"))
                                   : relu(conv(h!, "down", stride: 2))
                h = trunk(graph.addition(h!, conv(d, "guide"), name: nil), "convs", 2)
                out.append(conv(graph.concatTensors([h!, de], dimension: 4, name: nil), "head"))
                shapes.append((3, 8))
            }
            levels = shapes
        }
        heads = out
        // Compiled once for this room size. Its input and outputs live in buffers the app owns, so a scene change
        // copies nothing through the CPU and converts no layouts.
        executable = graph.compile(with: MPSGraphDevice(mtlDevice: device),
                                   feeds: [input: MPSGraphShapedType(shape: [1, 9, n, n, n] as [NSNumber], dataType: .float32)],
                                   targetTensors: heads, targetOperations: nil, compilationDescriptor: nil)
        inputBuffer = device.makeBuffer(length: 9 * n * n * n * 4, options: .storageModePrivate)!
        outputs = levels.enumerated().map { level, l in
            let size = n >> level
            return device.makeBuffer(length: l.batch * l.feats * size * size * size * 4, options: .storageModePrivate)!
        }
        let lib = try device.makeLibrary(source: packSource, options: nil)
        pack = try device.makeComputePipelineState(function: lib.makeFunction(name: "pack")!)
    }

    /// Encodes the conv net on inputBuffer, which the stamp kernel fills, then packs each level's features into
    /// RGBA textures, 4 features each, in the order of Weights.featureSizes. The shaders sample them trilinearly.
    func encode(to cb: MPSCommandBuffer, into textures: [MTLTexture]) {
        let shape = { (c: Int, s: Int) in [1, c, s, s, s] as [NSNumber] }
        let results = outputs.enumerated().map { level, buf in
            let s = n >> level
            return MPSGraphTensorData(buf, shape: [levels[level].batch, s, s, s, levels[level].feats] as [NSNumber], dataType: .float32)
        }
        _ = executable.encode(to: cb, inputs: [MPSGraphTensorData(inputBuffer, shape: shape(9, n), dataType: .float32)],
                              results: results, executionDescriptor: nil)
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pack)
        var t = 0
        for (level, out) in outputs.enumerated() {
            let size = n >> level, (batch, feats) = levels[level]
            var s = UInt32(size), k = UInt32(feats / 4)
            enc.setBytes(&s, length: 4, index: 1)
            enc.setBytes(&k, length: 4, index: 2)
            for b in 0..<batch {
                enc.setBuffer(out, offset: b * feats * size * size * size * 4, index: 0)
                enc.setTextures(Array(textures[t..<t + Int(k)]), range: 0..<Int(k))
                t += Int(k)
                enc.dispatchThreads(MTLSize(width: size, height: size, depth: size), threadsPerThreadgroup: MTLSize(width: 4, height: 4, depth: 4))
            }
        }
        enc.endEncoding()
    }
}

private let packSource = """
#include <metal_stdlib>
using namespace metal;
// f is one level's features as [x][y][z][4k], for one batch entry. Texture t holds features 4t to 4t + 3 at (x, y, z).
kernel void pack(device const float* f [[buffer(0)]], constant uint& n [[buffer(1)]], constant uint& k [[buffer(2)]],
                 array<texture3d<float, access::write>, 4> t [[texture(0)]], uint3 g [[thread_position_in_grid]]) {
    if (any(g >= n)) return;
    device const float4* v = (device const float4*)(f + ((g.x * n + g.y) * n + g.z) * 4 * k);
    for (uint i = 0; i < k; i++) t[i].write(v[i], g);
}
"""
